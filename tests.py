"""
tests.py
========
Unit tests for the reconciliation engine.

Run with:
    python -m pytest tests.py -v
or:
    python tests.py
"""

import math
import unittest
from datetime import datetime

import numpy as np

from reconciler import (
    Reconciler,
    Transaction,
    MatchResult,
    normalise_type,
    tokenise,
    lag_token,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def make_tx(
    tx_id: str,
    description: str,
    amount: float,
    tx_type: str = "DR",
    source: str = "bank",
    date_str: str = "2023-01-15",
) -> Transaction:
    tx = Transaction(
        tx_id=tx_id,
        date=datetime.strptime(date_str, "%Y-%m-%d"),
        description=description,
        amount=amount,
        tx_type=tx_type,
        source=source,
    )
    tx.tokens = tokenise(tx)
    return tx


def make_reconciler_with_data(bank_rows, reg_rows) -> Reconciler:
    """Build a Reconciler pre-loaded with in-memory transactions."""
    rec = Reconciler(state_file="/tmp/_test_state.json")
    for row in bank_rows:
        tx = make_tx(**row, source="bank")
        rec.bank_txs[tx.tx_id] = tx
    for row in reg_rows:
        tx = make_tx(**row, source="register")
        rec.reg_txs[tx.tx_id] = tx
    return rec


# ---------------------------------------------------------------------------
# normalise_type
# ---------------------------------------------------------------------------

class TestNormaliseType(unittest.TestCase):

    def test_debit_variants(self):
        for raw in ("DEBIT", "DR", "D", "debit", " DR "):
            self.assertEqual(normalise_type(raw), "DR",
                             f"Failed for raw={raw!r}")

    def test_credit_variants(self):
        for raw in ("CREDIT", "CR", "C", "credit", " CR "):
            self.assertEqual(normalise_type(raw), "CR",
                             f"Failed for raw={raw!r}")

    def test_unknown_passthrough(self):
        self.assertEqual(normalise_type("XYZ"), "XYZ")


# ---------------------------------------------------------------------------
# tokenise
# ---------------------------------------------------------------------------

class TestTokenise(unittest.TestCase):

    def test_basic_tokens_present(self):
        tx = make_tx("B001", "TRADER JOES", 50.00, tx_type="DR")
        tokens = tx.tokens
        self.assertIn("trader", tokens)
        self.assertIn("joes", tokens)
        self.assertIn("DR", tokens)

    def test_stopwords_removed(self):
        tx = make_tx("B002", "ATM at the bank", 200.00, tx_type="CR")
        self.assertNotIn("at", tx.tokens)
        self.assertNotIn("the", tx.tokens)

    def test_amount_buckets(self):
        lo  = make_tx("B003", "coffee", 4.50)
        mid = make_tx("B004", "grocery", 120.00)
        hi  = make_tx("B005", "rent", 1500.00)
        self.assertIn("amt_lo",  lo.tokens)
        self.assertIn("amt_mid", mid.tokens)
        self.assertIn("amt_hi",  hi.tokens)

    def test_type_token(self):
        cr = make_tx("B006", "salary", 5000.00, tx_type="CR")
        self.assertIn("CR", cr.tokens)

    def test_numbers_retained(self):
        tx = make_tx("B007", "AMAZON 1234", 25.00)
        self.assertIn("amazon", tx.tokens)
        self.assertIn("1234", tx.tokens)


# ---------------------------------------------------------------------------
# lag_token
# ---------------------------------------------------------------------------

class TestLagToken(unittest.TestCase):

    def test_zero_lag(self):
        self.assertEqual(lag_token(0), "lag_0")

    def test_within_range(self):
        for d in range(0, 6):
            self.assertEqual(lag_token(d), f"lag_{d}")

    def test_beyond_range(self):
        self.assertEqual(lag_token(6), "lag_6plus")
        self.assertEqual(lag_token(10), "lag_6plus")

    def test_negative_lag(self):
        # Negative lags (register ahead of bank) should use abs
        self.assertEqual(lag_token(-3), "lag_3")


# ---------------------------------------------------------------------------
# Unique-amount matching
# ---------------------------------------------------------------------------

class TestUniqueAmountMatching(unittest.TestCase):

    def _make_simple_rec(self):
        bank = [
            {"tx_id": "B001", "description": "BP GAS", "amount": 46.48},
            {"tx_id": "B002", "description": "TRADER JOES", "amount": 137.35},
            {"tx_id": "B003", "description": "SALARY", "amount": 5000.00,
             "tx_type": "CR"},
        ]
        reg = [
            {"tx_id": "R001", "description": "Fill up", "amount": 46.48},
            {"tx_id": "R002", "description": "Groceries", "amount": 137.35},
            {"tx_id": "R003", "description": "Income", "amount": 5000.00,
             "tx_type": "CR"},
        ]
        return make_reconciler_with_data(bank, reg)

    def test_correct_number_of_proposals(self):
        rec = self._make_simple_rec()
        proposals = rec.match_unique_amounts()
        self.assertEqual(len(proposals), 3)

    def test_correct_pairing(self):
        rec = self._make_simple_rec()
        proposals = rec.match_unique_amounts()
        pairs = {p.bank_id: p.reg_id for p in proposals}
        self.assertEqual(pairs["B001"], "R001")
        self.assertEqual(pairs["B002"], "R002")
        self.assertEqual(pairs["B003"], "R003")

    def test_method_label(self):
        rec = self._make_simple_rec()
        proposals = rec.match_unique_amounts()
        for p in proposals:
            self.assertEqual(p.method, "unique_amount")

    def test_confidence_range(self):
        rec = self._make_simple_rec()
        proposals = rec.match_unique_amounts()
        for p in proposals:
            self.assertGreater(p.confidence, 0.0)
            self.assertLessEqual(p.confidence, 1.0)

    def test_non_unique_amounts_skipped(self):
        """Two bank txs with the same amount should NOT produce a unique match."""
        bank = [
            {"tx_id": "B001", "description": "COFFEE A", "amount": 5.00},
            {"tx_id": "B002", "description": "COFFEE B", "amount": 5.00},
        ]
        reg = [
            {"tx_id": "R001", "description": "Coffee", "amount": 5.00},
            {"tx_id": "R002", "description": "Coffee", "amount": 5.00},
        ]
        rec = make_reconciler_with_data(bank, reg)
        proposals = rec.match_unique_amounts()
        self.assertEqual(len(proposals), 0)

    def test_date_diff_flag(self):
        """Large date difference should set a flag."""
        bank = [{"tx_id": "B001", "description": "RENT",
                 "amount": 1200.00, "date_str": "2023-01-20"}]
        reg  = [{"tx_id": "R001", "description": "Rent",
                 "amount": 1200.00, "date_str": "2023-01-01"}]
        rec = make_reconciler_with_data(bank, reg)
        proposals = rec.match_unique_amounts()
        self.assertEqual(len(proposals), 1)
        self.assertIn("date_diff", proposals[0].flag)


# ---------------------------------------------------------------------------
# QC workflow
# ---------------------------------------------------------------------------

class TestQCWorkflow(unittest.TestCase):

    def _rec_with_pending(self):
        bank = [{"tx_id": "B001", "description": "GAS", "amount": 55.00}]
        reg  = [{"tx_id": "R001", "description": "Fill up", "amount": 55.00}]
        rec = make_reconciler_with_data(bank, reg)
        rec.match_unique_amounts()
        return rec

    def test_accept_moves_to_confirmed(self):
        rec = self._rec_with_pending()
        self.assertIn("B001", rec.pending)
        rec.accept("B001")
        self.assertIn("B001", rec.confirmed)
        self.assertNotIn("B001", rec.pending)

    def test_reject_removes_from_pending(self):
        rec = self._rec_with_pending()
        rec.reject("B001")
        self.assertNotIn("B001", rec.pending)
        self.assertNotIn("B001", rec.confirmed)

    def test_accept_registers_reg_id(self):
        rec = self._rec_with_pending()
        rec.accept("B001")
        self.assertIn("R001", rec._matched_reg_ids)

    def test_accept_unknown_raises(self):
        rec = self._rec_with_pending()
        with self.assertRaises(KeyError):
            rec.accept("B999")

    def test_accept_above_threshold(self):
        rec = self._rec_with_pending()
        n = rec.accept_above_threshold(threshold=0.5)
        self.assertEqual(n, 1)
        self.assertIn("B001", rec.confirmed)


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

class TestEvaluation(unittest.TestCase):

    def _perfect_rec(self):
        """All 3 bank txs matched correctly."""
        bank = [
            {"tx_id": "B001", "description": "GAS",      "amount": 46.00},
            {"tx_id": "B002", "description": "GROCERY",  "amount": 137.00},
            {"tx_id": "B003", "description": "SALARY",   "amount": 5000.00,
             "tx_type": "CR"},
        ]
        reg = [
            {"tx_id": "R001", "description": "Fill up",  "amount": 46.00},
            {"tx_id": "R002", "description": "Groceries","amount": 137.00},
            {"tx_id": "R003", "description": "Income",   "amount": 5000.00,
             "tx_type": "CR"},
        ]
        rec = make_reconciler_with_data(bank, reg)
        rec.match_unique_amounts()
        rec.accept_all_pending()
        return rec

    def test_perfect_precision_recall(self):
        rec = self._perfect_rec()
        m = rec.evaluate()
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"],    1.0)
        self.assertAlmostEqual(m["f1"],        1.0)

    def test_partial_match_recall(self):
        """Only 1 of 2 txs matched → recall = 0.5."""
        bank = [
            {"tx_id": "B001", "description": "GAS",     "amount": 46.00},
            {"tx_id": "B002", "description": "GROCERY", "amount": 137.00},
        ]
        reg = [
            {"tx_id": "R001", "description": "Fill up",  "amount": 46.00},
            {"tx_id": "R002", "description": "Groceries","amount": 137.00},
        ]
        rec = make_reconciler_with_data(bank, reg)
        rec.match_unique_amounts()
        # Accept only the first proposal; reject (discard) the second
        proposals = sorted(rec.pending.keys())
        rec.accept(proposals[0])
        rec.reject(proposals[1])   # remove from pending so it's not counted
        m = rec.evaluate()
        self.assertAlmostEqual(m["recall"], 0.5)

    def test_f1_formula(self):
        """F1 = 2 * P * R / (P + R)."""
        rec = self._perfect_rec()
        m = rec.evaluate()
        expected_f1 = (2 * m["precision"] * m["recall"]
                       / (m["precision"] + m["recall"]))
        self.assertAlmostEqual(m["f1"], expected_f1, places=4)

    def test_zero_matches_metrics(self):
        bank = [{"tx_id": "B001", "description": "GAS", "amount": 46.00}]
        reg  = [{"tx_id": "R001", "description": "Gas",  "amount": 46.00}]
        rec = make_reconciler_with_data(bank, reg)
        m = rec.evaluate()
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["recall"],    0.0)
        self.assertEqual(m["f1"],        0.0)


# ---------------------------------------------------------------------------
# SVD matching (integration-level)
# ---------------------------------------------------------------------------

class TestSVDMatching(unittest.TestCase):

    def _build_seeded_rec(self, n_seed: int = 20) -> Reconciler:
        """
        Create a Reconciler seeded with n_seed confirmed unique-amount matches
        and a handful of remaining non-unique pairs for SVD to resolve.
        """
        import random
        random.seed(0)

        descriptions_bank = [
            "BP GAS", "TRADER JOES", "KROGER", "AMAZON", "NETFLIX",
            "SALARY", "ATM WITHDRAWAL", "ONLINE PMT ELEC", "WHOLE FOODS",
            "STARBUCKS",
        ]
        descriptions_reg = [
            "Fill up", "Groceries", "Food shopping", "Online purchase",
            "Streaming", "Income", "Cash", "Electric bill",
            "Organic grocery", "Coffee",
        ]

        bank_rows, reg_rows = [], []
        used_amounts = set()

        for i in range(n_seed + 5):
            while True:
                amt = round(random.uniform(5, 2000), 2)
                if amt not in used_amounts:
                    used_amounts.add(amt)
                    break
            bi = i % len(descriptions_bank)
            ri = i % len(descriptions_reg)
            d_off = random.randint(0, 4)
            bank_rows.append({
                "tx_id": f"B{i:03d}",
                "description": descriptions_bank[bi],
                "amount": amt,
                "date_str": f"2023-01-{15 + d_off:02d}",
            })
            reg_rows.append({
                "tx_id": f"R{i:03d}",
                "description": descriptions_reg[ri],
                "amount": amt,
                "date_str": f"2023-01-{14:02d}",
            })

        rec = make_reconciler_with_data(bank_rows, reg_rows)
        # Seed with first n_seed as confirmed matches
        for i in range(n_seed):
            bid = f"B{i:03d}"
            rid = f"R{i:03d}"
            m = MatchResult(
                bank_id=bid, reg_id=rid,
                confidence=0.99, method="unique_amount",
                date_diff=1, amount_diff=0.0,
            )
            rec.confirmed[bid] = m
            rec._matched_reg_ids.add(rid)
        return rec

    def test_svd_returns_proposals(self):
        rec = self._build_seeded_rec(n_seed=20)
        proposals = rec.match_svd(n_components=10)
        self.assertGreater(len(proposals), 0)

    def test_svd_proposals_have_correct_fields(self):
        rec = self._build_seeded_rec(n_seed=20)
        proposals = rec.match_svd(n_components=10)
        for p in proposals:
            self.assertEqual(p.method, "svd")
            self.assertGreaterEqual(p.confidence, 0.0)
            self.assertLessEqual(p.confidence, 1.0)
            self.assertIn(p.bank_id, rec.bank_txs)
            self.assertIn(p.reg_id,  rec.reg_txs)

    def test_svd_no_duplicate_reg_assignments(self):
        rec = self._build_seeded_rec(n_seed=20)
        proposals = rec.match_svd(n_components=10)
        reg_ids = [p.reg_id for p in proposals]
        self.assertEqual(len(reg_ids), len(set(reg_ids)),
                         "Duplicate register IDs in SVD proposals")

    def test_svd_fails_gracefully_with_insufficient_data(self):
        """SVD with fewer than 5 seed pairs should not crash."""
        rec = self._build_seeded_rec(n_seed=2)
        proposals = rec.match_svd(n_components=5)
        self.assertEqual(proposals, [])


# ---------------------------------------------------------------------------
# Cosine similarity helper
# ---------------------------------------------------------------------------

class TestCosineMatrix(unittest.TestCase):

    def test_identical_vectors(self):
        A = np.array([[1.0, 2.0, 3.0]])
        sim = Reconciler._cosine_matrix(A, A)
        self.assertAlmostEqual(sim[0, 0], 1.0, places=5)

    def test_orthogonal_vectors(self):
        A = np.array([[1.0, 0.0]])
        B = np.array([[0.0, 1.0]])
        sim = Reconciler._cosine_matrix(A, B)
        self.assertAlmostEqual(sim[0, 0], 0.0, places=5)

    def test_shape(self):
        A = np.random.rand(5, 10)
        B = np.random.rand(7, 10)
        sim = Reconciler._cosine_matrix(A, B)
        self.assertEqual(sim.shape, (5, 7))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)