#!/usr/bin/env python3
"""
main.py
=======
Command-line interface for the financial reconciliation system.

Usage examples
--------------
# Full automated run (match → auto-accept → evaluate):
    python main.py run --bank bank_statements.csv --register check_register.csv

# Interactive QC mode (review each match before accepting):
    python main.py run --bank bank_statements.csv --register check_register.csv --interactive

# Only unique-amount stage:
    python main.py run --bank bank_statements.csv --register check_register.csv --stage unique

# SVD only (loads prior state):
    python main.py run --bank bank_statements.csv --register check_register.csv --stage svd

# Show current evaluation metrics:
    python main.py eval --bank bank_statements.csv --register check_register.csv

# Show confirmed matches:
    python main.py show --bank bank_statements.csv --register check_register.csv
"""

import argparse
import sys
from pathlib import Path

from reconciler import Reconciler


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
RED    = "\033[31m"
CYAN   = "\033[36m"


def cprint(text: str, colour: str = RESET) -> None:
    print(f"{colour}{text}{RESET}")


def print_match_row(rec: Reconciler, m, label: str = "") -> None:
    bt = rec.bank_txs.get(m.bank_id)
    rt = rec.reg_txs.get(m.reg_id)
    b_desc = bt.description if bt else "?"
    r_desc = rt.description if rt else "?"
    b_date = bt.date.strftime("%Y-%m-%d") if bt else "?"
    r_date = rt.date.strftime("%Y-%m-%d") if rt else "?"
    b_amt  = bt.amount if bt else 0
    r_amt  = rt.amount if rt else 0

    conf_colour = GREEN if m.confidence >= 0.7 else (
        YELLOW if m.confidence >= 0.4 else RED
    )

    print(f"  {label}")
    print(f"    BANK   [{m.bank_id}] {b_date}  {b_desc:<35}  ${b_amt:>10.2f}")
    print(f"    REG    [{m.reg_id}] {r_date}  {r_desc:<35}  ${r_amt:>10.2f}")
    print(f"    conf={conf_colour}{m.confidence:.4f}{RESET}  "
          f"method={m.method}  date_diff={m.date_diff}d  "
          f"amt_diff=${m.amount_diff:.2f}"
          + (f"  {YELLOW}⚠ {m.flag}{RESET}" if m.flag else ""))
    print()


def print_metrics(metrics: dict) -> None:
    cprint("\n" + "=" * 50, BOLD)
    cprint("  EVALUATION METRICS", BOLD)
    cprint("=" * 50, BOLD)
    print(f"  Total transactions : {metrics['total_transactions']}")
    print(f"  Matched            : {metrics['matched']}")
    print(f"  Unmatched          : {metrics['unmatched']}")
    print(f"  True positives     : {metrics['true_positives']}")
    print(f"  False positives    : {metrics['false_positives']}")
    prec_col = GREEN if metrics['precision'] >= 0.85 else YELLOW
    rec_col  = GREEN if metrics['recall']    >= 0.85 else YELLOW
    f1_col   = GREEN if metrics['f1']        >= 0.85 else YELLOW
    print(f"  Precision          : "
          f"{prec_col}{metrics['precision']:.2%}{RESET}")
    print(f"  Recall             : "
          f"{rec_col}{metrics['recall']:.2%}{RESET}")
    print(f"  F1 Score           : "
          f"{f1_col}{metrics['f1']:.2%}{RESET}")
    cprint("=" * 50 + "\n", BOLD)


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> None:
    """Run the full (or partial) reconciliation pipeline."""

    rec = Reconciler(state_file=args.state)
    rec.load(args.bank, args.register)
    rec.load_state()

    # ---- Stage 1: unique-amount matching --------------------------------
    if args.stage in ("all", "unique"):
        cprint("\n── Stage 1: Unique-amount matching ──────────────────", CYAN)
        proposals = rec.match_unique_amounts()

        if args.interactive and proposals:
            _interactive_qc(rec, proposals)
        else:
            # Auto-accept
            n = rec.accept_above_threshold(threshold=0.0)
            cprint(f"  Auto-accepted {n} unique-amount matches", GREEN)

        metrics = rec.evaluate()
        print_metrics(metrics)
        rec.save_state()

    # ---- Stage 2: SVD matching ------------------------------------------
    if args.stage in ("all", "svd"):
        cprint("\n── Stage 2: SVD cross-language retrieval ─────────────", CYAN)
        proposals = rec.match_svd(n_components=args.components)

        if args.interactive and proposals:
            _interactive_qc(rec, proposals)
        else:
            n = rec.accept_above_threshold(threshold=args.threshold)
            cprint(f"  Auto-accepted {n} SVD matches "
                   f"(confidence ≥ {args.threshold:.2f})", GREEN)

        metrics = rec.evaluate()
        print_metrics(metrics)
        rec.save_state()

    # ---- Summary of remaining unmatched ---------------------------------
    unmatched_bank = [tid for tid in rec.bank_txs if tid not in rec.confirmed]
    if unmatched_bank:
        cprint(f"\n  {len(unmatched_bank)} bank transactions remain unmatched:",
               YELLOW)
        for tid in sorted(unmatched_bank)[:20]:
            bt = rec.bank_txs[tid]
            print(f"    {tid}  {bt.date.strftime('%Y-%m-%d')}  "
                  f"{bt.description:<35}  ${bt.amount:.2f}")
        if len(unmatched_bank) > 20:
            print(f"    ... and {len(unmatched_bank) - 20} more")


def cmd_eval(args: argparse.Namespace) -> None:
    """Load state and print evaluation metrics."""
    rec = Reconciler(state_file=args.state)
    rec.load(args.bank, args.register)
    rec.load_state()
    metrics = rec.evaluate()
    print_metrics(metrics)


def cmd_show(args: argparse.Namespace) -> None:
    """Display confirmed matches."""
    rec = Reconciler(state_file=args.state)
    rec.load(args.bank, args.register)
    rec.load_state()

    cprint(f"\n  Confirmed matches: {len(rec.confirmed)}", BOLD)
    for bid, m in sorted(rec.confirmed.items()):
        print_match_row(rec, m)


def cmd_improve(args: argparse.Namespace) -> None:
    """
    Demonstrate how the system improves with more training data by
    running SVD at multiple training-data fractions and reporting metrics.
    """
    import copy
    import random

    cprint("\n── Learning curve: SVD performance vs. training size ─────", CYAN)

    rec_full = Reconciler(state_file=args.state)
    rec_full.load(args.bank, args.register)

    # Build ground-truth seed (unique-amount matches)
    rec_full.match_unique_amounts()
    rec_full.accept_all_pending()
    all_confirmed_ids = list(rec_full.confirmed.keys())

    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    random.seed(42)
    random.shuffle(all_confirmed_ids)

    print(f"\n  {'Training pairs':>15}  {'Precision':>10}  "
          f"{'Recall':>10}  {'F1':>8}")
    print("  " + "-" * 50)

    for frac in fractions:
        n_train = max(5, int(len(all_confirmed_ids) * frac))
        seed_ids = all_confirmed_ids[:n_train]

        rec_test = Reconciler(state_file="_tmp_state.json")
        rec_test.load(args.bank, args.register)

        # Inject a subset of confirmed matches as the parallel corpus
        for bid in seed_ids:
            m = rec_full.confirmed[bid]
            rec_test.confirmed[bid] = m
            rec_test._matched_reg_ids.add(m.reg_id)

        # Run SVD on the rest
        rec_test.match_svd(n_components=args.components)
        rec_test.accept_above_threshold(threshold=0.0)
        m_dict = rec_test.evaluate()

        print(f"  {n_train:>15}  "
              f"{m_dict['precision']:>9.2%}  "
              f"{m_dict['recall']:>9.2%}  "
              f"{m_dict['f1']:>7.2%}")

    # Clean up temp file
    Path("_tmp_state.json").unlink(missing_ok=True)
    print()


# ---------------------------------------------------------------------------
# Interactive QC
# ---------------------------------------------------------------------------

def _interactive_qc(rec: Reconciler, proposals) -> None:
    """Walk the user through each proposal and accept/reject."""
    total = len(proposals)
    cprint(f"\n  QC Review: {total} proposals\n"
           "  [a] accept  [r] reject  [s] skip  [q] quit QC\n", BOLD)

    accepted = rejected = skipped = 0
    for i, m in enumerate(proposals, 1):
        print(f"  [{i}/{total}]", end="")
        print_match_row(rec, m)
        while True:
            choice = input("  → ").strip().lower()
            if choice in ("a", ""):
                rec.accept(m.bank_id)
                accepted += 1
                break
            elif choice == "r":
                rec.reject(m.bank_id)
                rejected += 1
                break
            elif choice == "s":
                skipped += 1
                break
            elif choice == "q":
                cprint(f"\n  QC ended early. "
                       f"accepted={accepted} rejected={rejected} "
                       f"skipped={skipped + total - i}", YELLOW)
                return
            else:
                print("  Invalid. Use a / r / s / q")

    cprint(f"\n  QC complete: accepted={accepted} "
           f"rejected={rejected} skipped={skipped}", GREEN)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Financial Reconciliation System (SVD / cross-language retrieval)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--bank",     required=True,
                        help="Path to bank_statements.csv")
    common.add_argument("--register", required=True,
                        help="Path to check_register.csv")
    common.add_argument("--state",    default="recon_state.json",
                        help="State file for persisting confirmed matches")
    common.add_argument("--components", type=int, default=40,
                        help="Number of SVD principal components (default 40)")

    sub = p.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", parents=[common],
                           help="Run the reconciliation pipeline")
    p_run.add_argument("--stage", choices=["all", "unique", "svd"],
                       default="all",
                       help="Which stage(s) to run (default: all)")
    p_run.add_argument("--interactive", action="store_true",
                       help="Interactive QC mode")
    p_run.add_argument("--threshold", type=float, default=0.0,
                       help="Min confidence for auto-accept in SVD stage")

    # eval
    p_ev = sub.add_parser("eval", parents=[common],
                           help="Print evaluation metrics for current state")

    # show
    p_sh = sub.add_parser("show", parents=[common],
                           help="Display all confirmed matches")

    # improve
    p_im = sub.add_parser("improve", parents=[common],
                           help="Show learning-curve: metrics vs training size")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "run":     cmd_run,
        "eval":    cmd_eval,
        "show":    cmd_show,
        "improve": cmd_improve,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()