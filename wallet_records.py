"""
signal-or-hype, stage 3: who was behind each jump?

What this script does, in plain English:
  1. Works out how every wallet did in every finished market:
     how much it bet, and how much it made or lost on those bets.
  2. For each jump, looks at the wallets that traded during it and asks:
     "Before this moment, had these wallets been right or wrong?"
  3. Adds those answers to the jump table.

The most important rule: NO PEEKING AT THE FUTURE. When we judge a jump
that happened on March 3rd, a wallet's track record may only include
markets that had already finished before March 3rd. Otherwise the model
would be cheating with information nobody had at the time.

Run it from the Terminal (after collect.py and find_jumps.py):
    python3 wallet_records.py

Output: data/jumps_with_wallets.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

from find_jumps import load_trades, DATA_DIR, MARKETS_FILE, JUMPS_FILE

OUT_FILE = os.path.join(DATA_DIR, "jumps_with_wallets.csv")


def add_profit(trades, winner_index):
    """Add each trade's profit, as if it were held until the market ended.

    A winning token pays $1 and a losing token pays $0.
      Buying at 0.30 a token that wins makes 0.70 per share.
      Buying at 0.30 a token that loses loses 0.30 per share.
      Selling is the mirror image.
    """
    payoff = (trades["outcome_index"] == winner_index).astype(float)
    per_share = np.where(trades["side"] == "BUY", payoff - trades["price"], trades["price"] - payoff)
    trades["profit"] = per_share * trades["size"]
    return trades


def build_wallet_history(markets):
    """One row per (wallet, market): dollars bet, profit, and when the market finished."""
    pieces = []
    for number, (_, market) in enumerate(markets.iterrows(), start=1):
        if number % 500 == 0:
            print(f"  read {number} of {len(markets)} markets", flush=True)
        trades = load_trades(market["condition_id"])
        if trades.empty:
            continue
        trades = add_profit(trades, market["winner_index"])
        # Dollars this wallet spent pushing the price up, and pushing it down.
        trades["usd_up"] = trades["usd"].where(trades["pushes_up"], 0.0)
        trades["usd_down"] = trades["usd"].where(~trades["pushes_up"], 0.0)
        summary = trades.groupby("proxy_wallet").agg(
            usd=("usd", "sum"), profit=("profit", "sum"),
            usd_up=("usd_up", "sum"), usd_down=("usd_down", "sum"),
        ).reset_index()
        # The smaller side. A wallet that only ever bet one way has 0 here.
        # A wallet that bet equally both ways has half its dollars here.
        summary["usd_minor_side"] = summary[["usd_up", "usd_down"]].min(axis=1)
        summary["condition_id"] = market["condition_id"]
        # When did the world learn the result? Use the close time, or the
        # last trade if the close time is missing.
        finished = pd.to_datetime(market.get("closed_time"), utc=True, errors="coerce")
        if pd.isna(finished):
            finished = trades["time"].max()
        summary["finished"] = finished
        pieces.append(summary)
    return pd.concat(pieces, ignore_index=True)


def record_before(history_by_wallet, wallets, moment, this_market, shrink_usd, two_sided_cutoff):
    """Each wallet's track record using only markets finished before `moment`."""
    history, rows_of_wallet = history_by_wallet
    positions = [rows_of_wallet[w] for w in wallets if w in rows_of_wallet]
    if positions:
        rows = history.iloc[np.concatenate(positions)]
    else:
        rows = history.iloc[0:0]
    rows = rows[(rows["finished"] < moment) & (rows["condition_id"] != this_market)]
    record = rows.groupby("proxy_wallet").agg(
        past_usd=("usd", "sum"), past_profit=("profit", "sum"), past_markets=("condition_id", "nunique"),
        past_minor=("usd_minor_side", "sum"),
    )
    # How two-sided has this wallet been? 0 = always picks a side,
    # 0.5 = bets both ways equally (market makers, arbitrage, hedgers).
    record["two_sidedness"] = record["past_minor"] / record["past_usd"].where(record["past_usd"] > 0)
    record["two_sided"] = record["two_sidedness"] >= two_sided_cutoff
    # Return per dollar bet. We add some "pretend" dollars to the bottom so a
    # wallet with one lucky $10 bet doesn't look like a genius.
    record["skill"] = record["past_profit"] / (record["past_usd"] + shrink_usd)
    return record


def describe_side(window_trades, record, prefix):
    """Summarise the track records of one side of a jump."""
    by_wallet = window_trades.groupby("proxy_wallet")["usd"].sum()
    total = by_wallet.sum()
    known = by_wallet[by_wallet.index.isin(record.index)]
    out = {
        f"{prefix}_usd": round(total, 2),
        f"{prefix}_wallets": len(by_wallet),
        f"{prefix}_wallets_with_history": len(known),
        f"{prefix}_share_usd_with_history": round(known.sum() / total, 4) if total > 0 else np.nan,
        f"{prefix}_skill": np.nan,
        f"{prefix}_avg_past_markets": np.nan,
        # share of this side's dollars from wallets that usually bet both ways
        f"{prefix}_share_usd_two_sided": np.nan,
        # skill again, but only counting wallets that usually pick a side
        f"{prefix}_skill_directional": np.nan,
    }
    if len(known) and known.sum() > 0:
        weights = known / known.sum()
        out[f"{prefix}_skill"] = round(float((record.loc[known.index, "skill"] * weights).sum()), 4)
        out[f"{prefix}_avg_past_markets"] = round(float((record.loc[known.index, "past_markets"] * weights).sum()), 2)

        two_sided = record.loc[known.index, "two_sided"]
        out[f"{prefix}_share_usd_two_sided"] = round(float(known[two_sided].sum() / total), 4)
        directional = known[~two_sided]
        if len(directional) and directional.sum() > 0:
            w = directional / directional.sum()
            out[f"{prefix}_skill_directional"] = round(float((record.loc[directional.index, "skill"] * w).sum()), 4)
    return out


def main():
    parser = argparse.ArgumentParser(description="Add wallet track records to each jump.")
    parser.add_argument("--shrink-usd", type=float, default=500, help="pretend dollars added to steady small-sample records")
    parser.add_argument("--two-sided-cutoff", type=float, default=0.25,
                        help="a wallet counts as two-sided if at least this share of its past dollars went against its main direction")
    args = parser.parse_args()

    markets = pd.read_csv(MARKETS_FILE)
    jumps = pd.read_csv(JUMPS_FILE, parse_dates=["jump_time"])
    if jumps.empty:
        print("No jumps found yet. Run find_jumps.py first.")
        return

    print(f"Building track records from {len(markets)} markets...")
    history = build_wallet_history(markets)
    # A lookup table: for each wallet, which rows of the history belong to it.
    # This makes finding a wallet's past much faster than searching every row.
    history_by_wallet = (history, history.groupby("proxy_wallet").indices)
    print(f"  {history['proxy_wallet'].nunique():,} wallets, {len(history):,} wallet-market records")

    print(f"Scoring the wallets behind {len(jumps)} jumps...")
    extra = []
    trades_cache = {}
    for number, (_, jump) in enumerate(jumps.iterrows(), start=1):
        if number % 500 == 0:
            print(f"  scored {number} of {len(jumps)} jumps", flush=True)
        cid = jump["condition_id"]
        if cid not in trades_cache:
            trades_cache = {cid: load_trades(cid)}  # keep only one market in memory
        trades = trades_cache[cid]

        when = jump["jump_time"]
        start = when - pd.Timedelta(minutes=int(jump.get("window_minutes", 60)))
        window = trades[(trades["time"] > start) & (trades["time"] <= when + pd.Timedelta(minutes=5))]

        went_up = jump["direction"] == "up"
        with_move = window[window["pushes_up"] == went_up]
        against = window[window["pushes_up"] != went_up]

        # Track records as they stood when the jump STARTED.
        record = record_before(history_by_wallet, window["proxy_wallet"].unique(), start, cid,
                               args.shrink_usd, args.two_sided_cutoff)

        row = {}
        row.update(describe_side(with_move, record, "with"))
        row.update(describe_side(against, record, "against"))
        # Positive = the better-informed money was pushing the jump.
        if not np.isnan(row["with_skill"]) and not np.isnan(row["against_skill"]):
            row["skill_gap"] = round(row["with_skill"] - row["against_skill"], 4)
        else:
            row["skill_gap"] = np.nan
        # The same gap, ignoring wallets that usually bet both ways.
        if not np.isnan(row["with_skill_directional"]) and not np.isnan(row["against_skill_directional"]):
            row["skill_gap_directional"] = round(row["with_skill_directional"] - row["against_skill_directional"], 4)
        else:
            row["skill_gap_directional"] = np.nan
        extra.append(row)

    result = pd.concat([jumps.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    result.to_csv(OUT_FILE, index=False)

    has_history = result["with_wallets_with_history"] > 0
    print()
    print(f"Jumps where at least one wallet pushing the move had a track record: "
          f"{has_history.sum()} of {len(result)} ({has_history.mean() * 100:.0f}%)")
    if has_history.any():
        print(f"  Typical share of the jump's dollars from wallets with a record: "
              f"{result.loc[has_history, 'with_share_usd_with_history'].median() * 100:.0f}%")
        two_sided = result.loc[has_history, "with_share_usd_two_sided"]
        print(f"  Typical share of the jump's dollars from two-sided wallets (market makers, hedgers): "
              f"{two_sided.median() * 100:.0f}%")
    print(f"Saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
