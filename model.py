"""
signal-or-hype, stage 4: the honest test.

The question: after a jump, can we predict whether it pointed at the real
winner BETTER than the market's own price does?

How the test is kept honest:
  1. Split by time. The model learns from older jumps and is scored on
     newer jumps it has never seen.
  2. No peeking. A jump is only used for learning if its market had
     already finished before the test period began. Otherwise the model
     would be learning from answers nobody knew yet.
  3. The bar to beat is the market itself. Right after a jump to 70 cents,
     the market is saying "70% chance". We check whether we can do better.

Four forecasts are compared on the same test jumps:
  A. Market price as it is
  B. Market price, corrected for its average over- or under-confidence
  C. B plus trading patterns (size, speed, number of wallets, concentration)
  D. C plus wallet track records (who was behind the jump)

Scores: Brier score and log loss. For both, LOWER is better.

Run it from the Terminal (after wallet_records.py):
    python3 model.py
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data"
JUMPS_FILE = os.path.join(DATA_DIR, "jumps_with_wallets.csv")
MARKETS_FILE = os.path.join(DATA_DIR, "markets.csv")
RESULTS_FILE = os.path.join(DATA_DIR, "model_results.csv")
PREDICTIONS_FILE = os.path.join(DATA_DIR, "test_predictions.csv")

PATTERN_FEATURES = [
    "abs_move", "log_usd", "log_wallets", "top_wallet_share",
    "share_usd_with_move", "log_hours_to_end",
]
WALLET_FEATURES = [
    "has_history", "with_share_usd_with_history", "with_skill_filled",
    "against_skill_filled", "has_gap", "skill_gap_dir_filled",
    "with_share_two_sided_filled",
]


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def prepare(jumps, markets):
    """Build the columns the models use."""
    df = jumps.merge(markets[["condition_id", "closed_time"]], on="condition_id", how="left")
    df["market_finished"] = pd.to_datetime(df["closed_time"], utc=True, errors="coerce")
    # If the close time is missing, estimate it from the jump time.
    estimate = df["jump_time"] + pd.to_timedelta(df["hours_before_market_end"], unit="h")
    df["market_finished"] = df["market_finished"].fillna(estimate)

    df["y"] = df["pointed_at_winner"].astype(int)
    # What the market itself says the chance is that the jump was right.
    up = df["direction"] == "up"
    df["market_prob"] = np.where(up, df["price_after"], 1 - df["price_after"]).clip(0.01, 0.99)
    df["market_logit"] = logit(df["market_prob"])

    df["abs_move"] = df["move"].abs()
    df["log_usd"] = np.log10(df["usd_volume"].clip(lower=1))
    df["log_wallets"] = np.log10(df["n_wallets"].clip(lower=1))
    df["log_hours_to_end"] = np.log10(df["hours_before_market_end"].clip(lower=1))

    df["has_history"] = (df["with_wallets_with_history"] > 0).astype(int)
    df["with_skill_filled"] = df["with_skill"].fillna(0)
    df["against_skill_filled"] = df["against_skill"].fillna(0)
    df["has_gap"] = df["skill_gap_directional"].notna().astype(int)
    df["skill_gap_dir_filled"] = df["skill_gap_directional"].fillna(0)
    df["with_share_two_sided_filled"] = df["with_share_usd_two_sided"].fillna(0)
    for col in PATTERN_FEATURES + WALLET_FEATURES:
        df[col] = df[col].fillna(0)
    return df


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_predict(train, test, features):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    model.fit(train[features], train["y"])
    return model.predict_proba(test[features])[:, 1], model


def bootstrap_gap(test, col_a, col_b, rounds, seed):
    """How sure are we that forecast B beats forecast A?

    We re-draw the test MARKETS (not single jumps, because jumps in the same
    market are related) many times and see how the Brier gap moves around.
    Returns the middle 95% range of (A minus B). Above zero = B is better.
    """
    rng = np.random.default_rng(seed)
    # Add up each market's errors once, so every re-draw is quick.
    err_a = (test[col_a] - test["y"]) ** 2
    err_b = (test[col_b] - test["y"]) ** 2
    per_market = pd.DataFrame({"a": err_a, "b": err_b, "n": 1, "m": test["condition_id"]}).groupby("m").sum()
    a, b, n = per_market["a"].values, per_market["b"].values, per_market["n"].values
    picks = rng.integers(0, len(n), size=(rounds, len(n)))
    gaps = (a[picks].sum(axis=1) - b[picks].sum(axis=1)) / n[picks].sum(axis=1)
    return np.percentile(gaps, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description="Test whether the model beats the market's own odds.")
    parser.add_argument("--train-share", type=float, default=0.7, help="share of jumps (by time) before the test period")
    parser.add_argument("--min-hours-to-end", type=float, default=24, help="ignore jumps this close to the market's end")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    jumps = pd.read_csv(JUMPS_FILE, parse_dates=["jump_time"])
    markets = pd.read_csv(MARKETS_FILE)
    df = prepare(jumps, markets)
    df = df[df["hours_before_market_end"] > args.min_hours_to_end].sort_values("jump_time")

    cutoff = df["jump_time"].quantile(args.train_share)
    test = df[df["jump_time"] >= cutoff].copy()
    # Learn only from jumps whose market had ALREADY finished by the cutoff.
    train = df[(df["jump_time"] < cutoff) & (df["market_finished"] < cutoff)].copy()
    dropped = int(((df["jump_time"] < cutoff) & (df["market_finished"] >= cutoff)).sum())

    print(f"Test period starts {cutoff:%Y-%m-%d}")
    print(f"  Learning from {len(train)} jumps in {train['condition_id'].nunique()} markets")
    print(f"  Testing on    {len(test)} jumps in {test['condition_id'].nunique()} markets")
    print(f"  Left out {dropped} older jumps whose markets had not finished by then (no peeking)")
    print()

    test["A_market"] = test["market_prob"]
    test["B_market_corrected"], _ = fit_predict(train, test, ["market_logit"])
    test["C_patterns"], _ = fit_predict(train, test, ["market_logit"] + PATTERN_FEATURES)
    test["D_patterns_and_wallets"], full_model = fit_predict(
        train, test, ["market_logit"] + PATTERN_FEATURES + WALLET_FEATURES)

    names = {
        "A_market": "A. Market price as it is",
        "B_market_corrected": "B. Market price, corrected",
        "C_patterns": "C. + trading patterns",
        "D_patterns_and_wallets": "D. + wallet track records",
    }
    rows = []
    for col, label in names.items():
        rows.append({
            "forecast": label,
            "brier": round(brier(test["y"], test[col]), 4),
            "log_loss": round(log_loss(test["y"], test[col]), 4),
            "right_side_pct": round(float(((test[col] > 0.5) == (test["y"] == 1)).mean()) * 100, 1),
        })
    results = pd.DataFrame(rows)
    print(f"How often a jump pointed at the winner in the test period: {test['y'].mean() * 100:.1f}%")
    print(f"What the market said on average:                           {test['market_prob'].mean() * 100:.1f}%")
    print()
    print(results.to_string(index=False))
    print("(Brier and log loss: lower is better.)")
    print()

    print("Is each step a real improvement? (95% range of the Brier gain; a range entirely above 0 means yes)")
    comparisons = [("A_market", "B_market_corrected"), ("B_market_corrected", "C_patterns"),
                   ("C_patterns", "D_patterns_and_wallets"), ("A_market", "D_patterns_and_wallets")]
    for a, b in comparisons:
        low, high = bootstrap_gap(test, a, b, args.bootstrap, args.seed)
        verdict = "better" if low > 0 else ("worse" if high < 0 else "no clear difference")
        print(f"  {names[b][:2]} vs {names[a][:2]}  gain {low:+.4f} to {high:+.4f}  -> {verdict}")
        results.loc[len(results)] = {"forecast": f"gain {b} over {a} (95% range)", "brier": round(low, 4), "log_loss": round(high, 4), "right_side_pct": np.nan}

    print()
    print("What the full model leaned on (bigger number = mattered more; sign shows direction):")
    features = ["market_logit"] + PATTERN_FEATURES + WALLET_FEATURES
    weights = full_model.named_steps["logisticregression"].coef_[0]
    for name, weight in sorted(zip(features, weights), key=lambda x: -abs(x[1])):
        print(f"  {name:32s} {weight:+.3f}")

    results.to_csv(RESULTS_FILE, index=False)
    keep = ["condition_id", "question", "jump_time", "direction", "price_before", "price_after", "y"] + list(names)
    test[keep].to_csv(PREDICTIONS_FILE, index=False)
    print()
    print(f"Saved to {RESULTS_FILE} and {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()
