"""
signal-or-hype, test 2: which jumps reverse within a day?

"Hype" means the price jumps and then drifts back. This script tests
whether we can tell, at the moment of a jump, if it is going to give back
more than half of its move within 24 hours.

The plan for this test was written in PLAN.md before it was run.

Three forecasts are compared on newer jumps the model has never seen:
  A. The average reversal rate (knows nothing about the individual jump)
  B. Trading patterns
  C. B plus wallet track records

Run it from the Terminal (after wallet_records.py):
    python3 reversal_model.py
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model import (DATA_DIR, JUMPS_FILE, MARKETS_FILE, PATTERN_FEATURES, WALLET_FEATURES,
                   prepare, brier, log_loss, fit_predict, bootstrap_gap)

RESULTS_FILE = os.path.join(DATA_DIR, "reversal_results.csv")
PREDICTIONS_FILE = os.path.join(DATA_DIR, "reversal_test_predictions.csv")


def main():
    parser = argparse.ArgumentParser(description="Test whether the model can tell which jumps reverse within a day.")
    parser.add_argument("--train-share", type=float, default=0.7)
    parser.add_argument("--min-hours-to-end", type=float, default=24)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    jumps = pd.read_csv(JUMPS_FILE, parse_dates=["jump_time"])
    markets = pd.read_csv(MARKETS_FILE)
    df = prepare(jumps, markets)
    df = df[df["hours_before_market_end"] > args.min_hours_to_end]
    df = df[df["kept_after_24h"].notna()].sort_values("jump_time").copy()

    # The thing we are predicting: 1 = gave back more than half the move.
    df["y"] = (df["kept_after_24h"] < 0.5).astype(int)
    df["dist_from_half"] = (df["price_after"] - 0.5).abs()
    patterns = PATTERN_FEATURES + ["dist_from_half"]

    cutoff = df["jump_time"].quantile(args.train_share)
    test = df[df["jump_time"] >= cutoff].copy()
    # Learn only from jumps whose 24-hour outcome was known before the test period.
    train = df[df["jump_time"] + pd.Timedelta(hours=24) < cutoff].copy()

    print(f"Test period starts {cutoff:%Y-%m-%d}")
    print(f"  Learning from {len(train)} jumps in {train['condition_id'].nunique()} markets "
          f"({train['y'].mean() * 100:.1f}% reversed)")
    print(f"  Testing on    {len(test)} jumps in {test['condition_id'].nunique()} markets "
          f"({test['y'].mean() * 100:.1f}% reversed)")
    print()

    test["A_average"] = train["y"].mean()
    test["B_patterns"], _ = fit_predict(train, test, patterns)
    test["C_patterns_and_wallets"], full_model = fit_predict(train, test, patterns + WALLET_FEATURES)

    names = {
        "A_average": "A. Average reversal rate",
        "B_patterns": "B. Trading patterns",
        "C_patterns_and_wallets": "C. + wallet track records",
    }
    rows = []
    for col, label in names.items():
        auc = 0.5 if test[col].nunique() == 1 else roc_auc_score(test["y"], test[col])
        rows.append({"forecast": label,
                     "brier": round(brier(test["y"], test[col]), 4),
                     "log_loss": round(log_loss(test["y"], test[col]), 4),
                     "auc": round(float(auc), 3)})
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    print("(Brier and log loss: lower is better. AUC: 0.5 is a coin flip, 1.0 is perfect.)")
    print()

    print("Is each step a real improvement? (95% range of the Brier gain; entirely above 0 means yes)")
    for a, b in [("A_average", "B_patterns"), ("B_patterns", "C_patterns_and_wallets"),
                 ("A_average", "C_patterns_and_wallets")]:
        low, high = bootstrap_gap(test, a, b, args.bootstrap, args.seed)
        verdict = "better" if low > 0 else ("worse" if high < 0 else "no clear difference")
        print(f"  {names[b][:2]} vs {names[a][:2]}  gain {low:+.4f} to {high:+.4f}  -> {verdict}")
        results.loc[len(results)] = {"forecast": f"gain {b} over {a} (95% range)",
                                     "brier": round(low, 4), "log_loss": round(high, 4), "auc": np.nan}

    print()
    print("Test jumps sorted by the full model's predicted chance of reversing:")
    test["group"] = pd.qcut(test["C_patterns_and_wallets"].rank(method="first"), 3,
                            labels=["least likely", "middle", "most likely"])
    thirds = test.groupby("group", observed=True).agg(
        jumps=("y", "size"), predicted=("C_patterns_and_wallets", "mean"), actually_reversed=("y", "mean"))
    print((thirds.assign(predicted=(thirds["predicted"] * 100).round(1),
                         actually_reversed=(thirds["actually_reversed"] * 100).round(1))).to_string())

    print()
    print("What the full model leaned on (sign shows direction: + means more likely to reverse):")
    weights = full_model.named_steps["logisticregression"].coef_[0]
    for name, weight in sorted(zip(patterns + WALLET_FEATURES, weights), key=lambda x: -abs(x[1])):
        print(f"  {name:32s} {weight:+.3f}")

    results.to_csv(RESULTS_FILE, index=False)
    keep = ["condition_id", "question", "jump_time", "direction", "price_before", "price_after",
            "kept_after_24h", "y"] + list(names)
    test[keep].to_csv(PREDICTIONS_FILE, index=False)
    print()
    print(f"Saved to {RESULTS_FILE} and {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()
