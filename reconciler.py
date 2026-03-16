"""
reconciler.py
=============
Core financial reconciliation engine.

Implements the two-stage pipeline described in:
  Chew, P.A. (2020). Unsupervised-Learning Financial Reconciliation:
  a Robust, Accurate Approach Inspired by Machine Translation.
  ICAIF '20, New York, NY, USA.

Stage 1 – Unique-amount matching:
    Transactions whose monetary amount appears exactly once in both
    datasets are matched automatically (near-100 % precision).
    These "seed" pairs form the initial parallel corpus.

Stage 2 – SVD / cross-language retrieval matching:
    Inspired by cross-language information retrieval (Dumais et al. 1996).
    Each transaction is treated as a "sentence" in a financial language;
    token alignment across the two languages is learned via mutual
    information, a term-by-transaction matrix is built, multiplied by the
    alignment matrix, then factorised with SVD.  Unmatched transactions
    from both sides are projected into the shared semantic space and
    matched by cosine similarity.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.linalg import svd as np_svd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Transaction:
    """Unified representation of a bank or register transaction."""
    tx_id: str
    date: datetime
    description: str
    amount: float
    tx_type: str          # normalised to 'DR' or 'CR'
    source: str           # 'bank' or 'register'
    category: str = ""
    notes: str = ""
    balance: float = 0.0
    tokens: List[str] = field(default_factory=list)   # filled by tokenise()


@dataclass
class MatchResult:
    """A proposed or confirmed match between one bank and one register tx."""
    bank_id: str
    reg_id: str
    confidence: float          # 0.0 – 1.0
    method: str                # 'unique_amount' | 'svd' | 'manual'
    date_diff: int             # abs(bank_date - reg_date) in days
    amount_diff: float         # abs(bank_amount - reg_amount)
    flag: str = ""             # warning messages


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_STOPWORDS = {"the", "a", "an", "in", "on", "at", "for", "to", "of", "and",
              "or", "with", "by", "#", "&"}

_TYPE_MAP = {
    "DEBIT": "DR", "CREDIT": "CR",
    "DR": "DR", "CR": "CR",
    "D": "DR", "C": "CR",
}


def normalise_type(raw: str) -> str:
    return _TYPE_MAP.get(raw.strip().upper(), raw.strip().upper())


def tokenise(tx: Transaction) -> List[str]:
    """
    Convert a transaction into a bag-of-tokens used for term alignment.

    Tokens are drawn from:
      - individual words in the description (lower-cased, alpha-only)
      - the transaction type  ('DR' or 'CR')
      - a date-lag bucket     ('lag_0', 'lag_1', … 'lag_5', 'lag_6plus')
        NOTE: the lag is only meaningful for *matched* pairs; for
        unmatched transactions we emit a generic 'lag_unknown' token
        that contributes nothing to alignment but keeps the vector
        dimension consistent.
      - the amount bucket     ('amt_lo', 'amt_mid', 'amt_hi')
    """
    tokens: List[str] = []

    # Description words
    raw_words = re.sub(r"[^a-zA-Z0-9 ]", " ", tx.description).lower().split()
    tokens += [w for w in raw_words if w not in _STOPWORDS and len(w) > 1]

    # Type
    tokens.append(tx.tx_type)

    # Amount bucket (broad, so similar amounts share a token)
    if tx.amount < 50:
        tokens.append("amt_lo")
    elif tx.amount < 500:
        tokens.append("amt_mid")
    else:
        tokens.append("amt_hi")

    return tokens


def lag_token(days: int) -> str:
    """Return a date-lag feature token for a matched pair."""
    d = abs(days)
    if d <= 5:
        return f"lag_{d}"
    return "lag_6plus"


# ---------------------------------------------------------------------------
# Main reconciler class
# ---------------------------------------------------------------------------

class Reconciler:
    """
    Financial reconciliation using unsupervised SVD-based cross-language
    retrieval, seeded by unique-amount matching.

    Usage
    -----
    rec = Reconciler()
    rec.load("bank.csv", "register.csv")
    unique_matches = rec.match_unique_amounts()
    svd_matches    = rec.match_svd(n_components=40)
    metrics        = rec.evaluate()
    """

    # Date-difference threshold beyond which a match is flagged (days)
    DATE_FLAG_THRESHOLD = 7

    def __init__(self, state_file: Optional[str] = None):
        self.bank_txs: Dict[str, Transaction] = {}
        self.reg_txs:  Dict[str, Transaction] = {}

        # Confirmed matches (bank_id -> MatchResult) – the "parallel corpus"
        self.confirmed: Dict[str, MatchResult] = {}

        # Pending proposals awaiting QC
        self.pending: Dict[str, MatchResult] = {}

        # Set of register IDs already consumed by a confirmed match
        self._matched_reg_ids: set = set()

        self.state_file = state_file or "recon_state.json"

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def load(self, bank_path: str, register_path: str) -> None:
        """Load bank and register CSVs into memory."""
        self.bank_txs = self._read_bank(bank_path)
        self.reg_txs  = self._read_register(register_path)
        print(f"[load] bank={len(self.bank_txs)} txs  "
              f"register={len(self.reg_txs)} txs")

    def _read_bank(self, path: str) -> Dict[str, Transaction]:
        txs = {}
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                tx = Transaction(
                    tx_id=row["transaction_id"].strip(),
                    date=datetime.strptime(row["date"].strip(), "%Y-%m-%d"),
                    description=row["description"].strip(),
                    amount=float(row["amount"]),
                    tx_type=normalise_type(row["type"]),
                    source="bank",
                    balance=float(row.get("balance", 0) or 0),
                )
                tx.tokens = tokenise(tx)
                txs[tx.tx_id] = tx
        return txs

    def _read_register(self, path: str) -> Dict[str, Transaction]:
        txs = {}
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                tx = Transaction(
                    tx_id=row["transaction_id"].strip(),
                    date=datetime.strptime(row["date"].strip(), "%Y-%m-%d"),
                    description=row["description"].strip(),
                    amount=float(row["amount"]),
                    tx_type=normalise_type(row["type"]),
                    source="register",
                    category=row.get("category", "").strip(),
                    notes=row.get("notes", "").strip(),
                )
                tx.tokens = tokenise(tx)
                txs[tx.tx_id] = tx
        return txs

    def save_state(self) -> None:
        """Persist confirmed matches to JSON so the system learns over time."""
        state = {
            "confirmed": {
                bid: {
                    "bank_id": m.bank_id, "reg_id": m.reg_id,
                    "confidence": m.confidence, "method": m.method,
                    "date_diff": m.date_diff, "amount_diff": m.amount_diff,
                    "flag": m.flag,
                }
                for bid, m in self.confirmed.items()
            }
        }
        with open(self.state_file, "w") as fh:
            json.dump(state, fh, indent=2)
        print(f"[state] saved {len(self.confirmed)} confirmed matches "
              f"→ {self.state_file}")

    def load_state(self) -> None:
        """Reload previously confirmed matches (the parallel corpus)."""
        if not os.path.exists(self.state_file):
            return
        with open(self.state_file) as fh:
            state = json.load(fh)
        for bid, d in state["confirmed"].items():
            m = MatchResult(**d)
            self.confirmed[bid] = m
            self._matched_reg_ids.add(m.reg_id)
        print(f"[state] loaded {len(self.confirmed)} confirmed matches "
              f"from {self.state_file}")

    # ------------------------------------------------------------------
    # Stage 1 – Unique-amount matching
    # ------------------------------------------------------------------

    def match_unique_amounts(self) -> List[MatchResult]:
        """
        Match transactions whose dollar amount is globally unique in
        both datasets.  Confidence = 1 - P(spurious), estimated as
        1 / (number of transactions with that amount across both sides).

        Returns a list of MatchResult proposals (not yet confirmed).
        """
        unmatched_bank = [t for tid, t in self.bank_txs.items()
                          if tid not in self.confirmed]
        unmatched_reg  = [t for tid, t in self.reg_txs.items()
                          if tid not in self._matched_reg_ids]

        # Count occurrences of each rounded amount in each corpus
        bank_amt_count = Counter(round(t.amount, 2) for t in unmatched_bank)
        reg_amt_count  = Counter(round(t.amount, 2) for t in unmatched_reg)

        # Index by amount
        bank_by_amt: Dict[float, List[Transaction]] = defaultdict(list)
        reg_by_amt:  Dict[float, List[Transaction]] = defaultdict(list)
        for t in unmatched_bank:
            bank_by_amt[round(t.amount, 2)].append(t)
        for t in unmatched_reg:
            reg_by_amt[round(t.amount, 2)].append(t)

        proposals: List[MatchResult] = []
        for amt, bank_list in bank_by_amt.items():
            if bank_amt_count[amt] == 1 and reg_amt_count[amt] == 1:
                bt = bank_list[0]
                rt = reg_by_amt[amt][0]
                date_diff = int((bt.date - rt.date).days)
                amount_diff = abs(bt.amount - rt.amount)
                confidence = self._unique_confidence(amt, date_diff)
                flag = ""
                if abs(date_diff) > self.DATE_FLAG_THRESHOLD:
                    flag = (f"date_diff={date_diff}d exceeds "
                            f"{self.DATE_FLAG_THRESHOLD}d threshold")
                if bt.tx_type != rt.tx_type:
                    flag += (" | type_mismatch: "
                             f"{bt.tx_type} vs {rt.tx_type}")
                proposals.append(MatchResult(
                    bank_id=bt.tx_id,
                    reg_id=rt.tx_id,
                    confidence=confidence,
                    method="unique_amount",
                    date_diff=date_diff,
                    amount_diff=amount_diff,
                    flag=flag,
                ))

        self.pending.update({p.bank_id: p for p in proposals})
        print(f"[unique_amount] proposed {len(proposals)} matches")
        return proposals

    @staticmethod
    def _unique_confidence(amount: float, date_diff: int) -> float:
        """
        Heuristic confidence for a unique-amount match.
        Starts at 0.99 and decays slightly with large date gaps.
        """
        base = 0.99
        penalty = max(0.0, (abs(date_diff) - 5) * 0.01)
        return round(max(0.80, base - penalty), 4)

    # ------------------------------------------------------------------
    # Stage 2 – SVD cross-language retrieval
    # ------------------------------------------------------------------

    def match_svd(self, n_components: int = 40) -> List[MatchResult]:
        """
        Apply SVD-based cross-language retrieval to unmatched transactions.

        Algorithm (following Chew 2020 / Dumais et al. 1996):
          1. Build a vocabulary from tokens of all confirmed-match pairs
             (the "parallel corpus").
          2. Compute mutual information for every (bank_token, reg_token)
             co-occurrence → sparse alignment matrix A.
          3. Build a term-by-transaction matrix T for confirmed pairs
             (concatenated bank + register sides).
          4. Compute M = A @ T, then factorise M = U S Vᵀ via SVD,
             keeping the top-k components.
          5. Project each unmatched bank and register transaction into
             the shared semantic space using U.
          6. For each unmatched bank tx, find its nearest unmatched
             register tx by cosine similarity.  Confidence = cosine score.
        """
        # Gather parallel corpus from confirmed matches
        parallel: List[Tuple[Transaction, Transaction]] = []
        for bid, m in self.confirmed.items():
            if bid in self.bank_txs and m.reg_id in self.reg_txs:
                parallel.append(
                    (self.bank_txs[bid], self.reg_txs[m.reg_id])
                )

        if len(parallel) < 5:
            print("[svd] too few confirmed pairs for training – "
                  "run unique_amount matching first")
            return []

        print(f"[svd] training on {len(parallel)} confirmed pairs, "
              f"n_components={n_components}")

        # Step 1 – combined vocabulary (bank ∪ register tokens)
        bank_vocab, reg_vocab = self._build_vocabularies(parallel)
        combined_vocab = sorted(set(bank_vocab) | set(reg_vocab))

        # Step 2 – mutual information alignment matrix  (V × V)
        A = self._alignment_matrix(parallel, bank_vocab, reg_vocab,
                                   combined_vocab)

        # Step 3 – term-by-transaction matrix  (V × 2N)
        T = self._term_transaction_matrix(parallel, combined_vocab)

        # Step 4 – SVD
        k = min(n_components, min(T.shape) - 1)
        M = A @ T
        U, S, Vt = np_svd(M, full_matrices=False)
        U_k = U[:, :k]          # shape: (vocab_size, k)

        # Step 5 – project unmatched transactions
        unmatched_bank = [
            t for tid, t in self.bank_txs.items()
            if tid not in self.confirmed
        ]
        unmatched_reg = [
            t for tid, t in self.reg_txs.items()
            if tid not in self._matched_reg_ids
        ]

        if not unmatched_bank or not unmatched_reg:
            print("[svd] no unmatched transactions remaining")
            return []

        bank_vecs = self._project(unmatched_bank, combined_vocab, U_k)
        reg_vecs  = self._project(unmatched_reg,  combined_vocab, U_k)

        # Step 6 – nearest-neighbour matching by cosine similarity
        proposals = self._nearest_neighbour(
            unmatched_bank, bank_vecs,
            unmatched_reg,  reg_vecs,
        )

        self.pending.update({p.bank_id: p for p in proposals})
        print(f"[svd] proposed {len(proposals)} matches")
        return proposals

    # --- SVD internals ---------------------------------------------------

    def _build_vocabularies(
        self,
        parallel: List[Tuple[Transaction, Transaction]],
    ) -> Tuple[List[str], List[str]]:
        """Return sorted lists of unique tokens for bank and register."""
        bank_tokens: set = set()
        reg_tokens:  set = set()
        for bt, rt in parallel:
            bank_tokens.update(bt.tokens)
            reg_tokens.update(rt.tokens)
        return sorted(bank_tokens), sorted(reg_tokens)

    def _alignment_matrix(
        self,
        parallel: List[Tuple[Transaction, Transaction]],
        bank_vocab: List[str],
        reg_vocab:  List[str],
        combined_vocab: List[str],
    ) -> np.ndarray:
        """
        Build alignment matrix A of shape
        (len(combined_vocab), len(combined_vocab)).

        The combined vocabulary is bank_vocab ∪ reg_vocab.  Cells
        A[i, j] encode the mutual information between token_i (typically
        from the bank side) and token_j (typically from the register side).

        I(A;B) = Σ p(a,b) log[ p(a,b) / (p(a)·p(b)) ]   [Chew eq. 1]
        """
        N = len(parallel)
        vocab_idx = {t: i for i, t in enumerate(combined_vocab)}

        V = len(combined_vocab)
        co_count  = np.zeros((V, V))
        tok_count = np.zeros(V)

        for bt, rt in parallel:
            b_set = set(bt.tokens)
            r_set = set(rt.tokens)
            for tok in b_set | r_set:
                if tok in vocab_idx:
                    tok_count[vocab_idx[tok]] += 1
            for b in b_set:
                for r in r_set:
                    if b in vocab_idx and r in vocab_idx:
                        co_count[vocab_idx[b], vocab_idx[r]] += 1

        # Mutual information
        A = np.zeros((V, V))
        for i in range(V):
            for j in range(V):
                p_ab = co_count[i, j] / N
                p_a  = tok_count[i]   / N
                p_b  = tok_count[j]   / N
                if p_ab > 0 and p_a > 0 and p_b > 0:
                    A[i, j] = p_ab * math.log(p_ab / (p_a * p_b))

        # Keep only the max-MI alignment per row (sparse / one-to-one)
        A_sparse = np.zeros_like(A)
        for i in range(V):
            if A[i].max() > 0:
                j = int(np.argmax(A[i]))
                A_sparse[i, j] = A[i, j]

        return A_sparse

    def _term_transaction_matrix(
        self,
        parallel: List[Tuple[Transaction, Transaction]],
        combined_vocab: List[str],
    ) -> np.ndarray:
        """
        Build a term-by-transaction matrix T of shape
        (len(combined_vocab), 2 * len(parallel)).

        Columns 0..N-1  → bank transactions
        Columns N..2N-1 → register transactions

        Cell values are TF-IDF log-weighted frequencies.
        """
        vocab_idx = {t: i for i, t in enumerate(combined_vocab)}
        V = len(combined_vocab)
        N = len(parallel)
        T = np.zeros((V, 2 * N))
        df = np.zeros(V)

        for col, (bt, rt) in enumerate(parallel):
            for tok, cnt in Counter(bt.tokens).items():
                if tok in vocab_idx:
                    T[vocab_idx[tok], col] = 1 + math.log(cnt)
                    df[vocab_idx[tok]] += 1
            for tok, cnt in Counter(rt.tokens).items():
                if tok in vocab_idx:
                    T[vocab_idx[tok], N + col] = 1 + math.log(cnt)
                    df[vocab_idx[tok]] += 1

        idf = np.log((N + 1) / (df + 1)) + 1
        return T * idf[:, np.newaxis]

    def _project(
        self,
        txs: List[Transaction],
        combined_vocab: List[str],
        U_k: np.ndarray,
    ) -> np.ndarray:
        """
        Project a list of transactions into the k-dimensional semantic space.

        For each transaction, build its term vector (same dimension as the
        rows of U_k), then compute  v_proj = v @ U_k.
        """
        vocab_idx = {t: i for i, t in enumerate(combined_vocab)}
        n_terms   = len(combined_vocab)
        k         = U_k.shape[1]
        vecs      = np.zeros((len(txs), k))

        for row, tx in enumerate(txs):
            v = np.zeros(n_terms)
            freq: Counter = Counter(tx.tokens)
            for tok, cnt in freq.items():
                if tok in vocab_idx:
                    v[vocab_idx[tok]] = 1 + math.log(cnt)
            vecs[row] = v @ U_k

        return vecs

    @staticmethod
    def _cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Return cosine similarity matrix of shape (len(A), len(B))."""
        norm_A = np.linalg.norm(A, axis=1, keepdims=True) + 1e-10
        norm_B = np.linalg.norm(B, axis=1, keepdims=True) + 1e-10
        return (A / norm_A) @ (B / norm_B).T

    def _nearest_neighbour(
        self,
        bank_txs:  List[Transaction],
        bank_vecs: np.ndarray,
        reg_txs:   List[Transaction],
        reg_vecs:  np.ndarray,
    ) -> List[MatchResult]:
        """
        Greedy one-to-one matching: assign each bank tx to the highest-
        cosine-similarity register tx that has not yet been claimed.
        """
        cos_sim = self._cosine_matrix(bank_vecs, reg_vecs)  # (B, R)

        used_reg: set = set()
        proposals: List[MatchResult] = []

        # Sort bank txs by their best available cosine score (descending)
        best_scores = cos_sim.max(axis=1)
        order = np.argsort(-best_scores)

        for bi in order:
            bt = bank_txs[bi]
            # Find best unused register tx
            row = cos_sim[bi].copy()
            row[list(used_reg)] = -1
            ri = int(np.argmax(row))
            if row[ri] <= 0:
                continue
            rt = reg_txs[ri]
            used_reg.add(ri)

            date_diff   = int((bt.date - rt.date).days)
            amount_diff = abs(bt.amount - rt.amount)
            confidence  = float(row[ri])
            flag = ""
            if abs(date_diff) > Reconciler.DATE_FLAG_THRESHOLD:
                flag = (f"date_diff={date_diff}d exceeds "
                        f"{Reconciler.DATE_FLAG_THRESHOLD}d threshold")
            if amount_diff > 0.05:
                flag += f" | amount_diff={amount_diff:.2f}"
            if bt.tx_type != rt.tx_type:
                flag += (f" | type_mismatch: {bt.tx_type} vs {rt.tx_type}")

            proposals.append(MatchResult(
                bank_id=bt.tx_id,
                reg_id=rt.tx_id,
                confidence=round(confidence, 4),
                method="svd",
                date_diff=date_diff,
                amount_diff=round(amount_diff, 4),
                flag=flag.strip(" |"),
            ))

        return proposals

    # ------------------------------------------------------------------
    # QC workflow
    # ------------------------------------------------------------------

    def accept(self, bank_id: str) -> None:
        """Mark a pending match as confirmed (human QC accept)."""
        if bank_id not in self.pending:
            raise KeyError(f"No pending match for bank_id={bank_id}")
        m = self.pending.pop(bank_id)
        self.confirmed[bank_id] = m
        self._matched_reg_ids.add(m.reg_id)

    def reject(self, bank_id: str) -> None:
        """Remove a pending match and return both txs to the unmatched pool."""
        if bank_id in self.pending:
            self.pending.pop(bank_id)

    def accept_all_pending(self) -> int:
        """Accept all pending matches (for automated / demo runs)."""
        ids = list(self.pending.keys())
        for bid in ids:
            self.accept(bid)
        return len(ids)

    def accept_above_threshold(self, threshold: float = 0.5) -> int:
        """Accept all pending matches whose confidence >= threshold."""
        ids = [bid for bid, m in self.pending.items()
               if m.confidence >= threshold]
        for bid in ids:
            self.accept(bid)
        return len(ids)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> Dict:
        """
        Compute precision, recall, and F1.

        Because the dataset is synthetic and bank_id Bxxxx corresponds
        to register_id Rxxxx (same suffix), we can derive ground-truth
        automatically: the correct match for B0047 is R0047.
        """
        all_matches = {**self.confirmed, **self.pending}

        true_pos = 0
        false_pos = 0
        for bid, m in all_matches.items():
            expected_rid = "R" + bid[1:]    # B0047 → R0047
            if m.reg_id == expected_rid:
                true_pos += 1
            else:
                false_pos += 1

        total = len(self.bank_txs)
        matched = len(all_matches)
        unmatched = total - matched

        precision = true_pos / matched if matched > 0 else 0.0
        recall    = true_pos / total
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        return {
            "total_transactions": total,
            "matched": matched,
            "unmatched": unmatched,
            "true_positives": true_pos,
            "false_positives": false_pos,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }