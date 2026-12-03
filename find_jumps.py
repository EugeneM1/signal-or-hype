"""
signal-or-hype, stage 2: find the jumps.

What this script does, in plain English:
  1. Reads the trades saved by collect.py.
  2. Rebuilds each market's price over time (the "Yes" price, 0 to 1).
  3. Finds every moment the price moved a lot in a short time (a "jump").
  4. For each jump, records what the trading looked like and what happened
     afterwards: did the move hold, and did it point at the eventual winner?

Run it from the Terminal:
    python3 find_jumps.py

Output: data/jumps.csv (one row per jump)
"""

import argparse
import os

import numpy as np
import pandas as pd

DATA_DIR = "data"
TRADES_DIR = os.path.join(DATA_DIR, "trades")
MARKETS_FILE = os.path.join(DATA_DIR, "markets.csv")
JUMPS_FILE = os.path.join(DATA_DIR, "jumps.csv")

BAR = "5min"            # we look at the price once every 5 minutes
BARS_PER_HOUR = 12


def load_trades(condition_id):
    """Read one market's trades and add the columns we need."""
    trades = pd.read_csv(os.path.join(TRADES_DIR, condition_id + ".csv"))
    if trades.empty:
        return trades
    trades["time"] = pd.to_datetime(trades["timestamp"], unit="s", utc=True)
    trades["usd"] = trades["price"] * trades["size"]

    # Every market has two tokens, Yes (index 0) and No (index 1).
    # A No price of 0.80 is the same thing as a Yes price of 0.20,
    # so we convert everything into one "Yes price".
    is_yes = trades["outcome_index"] == 0
    trades["yes_price"] = np.where(is_yes, trades["price"], 1 - trades["price"])

    # Did this trade push the Yes price UP or DOWN?
    # Buying Yes or selling No pushes it up. The opposite pushes it down.
    buying = trades["side"] == "BUY"
    trades["pushes_up"] = (is_yes & buying) | (~is_yes & ~buying)
    return trades.sort_values("time").reset_index(drop=True)


def find_jumps_in_market(market, trades, args):
    """Return a list of jumps (as dictionaries) for one market."""
    # Price every 5 minutes: the last trade in each 5-minute slot,
    # carried forward when nobody traded.
    price = trades.set_index("time")["yes_price"].resample(BAR).last().ffill()
    window = int(args.window_minutes / 5)
    change = price - price.shift(window)

    final_yes = 1.0 if market["winner_index"] == 0 else 0.0
    market_end = trades["time"].max()
    # Trades are sorted by time, so we can jump straight to a time window
    # instead of scanning every trade (much faster on big datasets).
    trade_times = trades["time"].values

    jumps = []
    skip_until = None
    for when in change.index[change.abs() >= args.min_move]:
        if skip_until is not None and when < skip_until:
            continue  # still inside the previous jump, don't count it twice

        start = when - pd.Timedelta(minutes=args.window_minutes)
        before = price.loc[start] if start in price.index else np.nan
        after = price.loc[when]
        if np.isnan(before):
            continue
        # Ignore moves that start when the market is already nearly decided.
        if not (0.05 <= before <= 0.95):
            continue

        first = np.searchsorted(trade_times, start.to_datetime64(), side="right")
        last = np.searchsorted(trade_times, (when + pd.Timedelta(minutes=5)).to_datetime64(), side="right")
        in_window = trades.iloc[first:last]
        usd = in_window["usd"].sum()
        # Ignore "jumps" made by a couple of tiny trades in an empty market.
        if len(in_window) < args.min_trades or usd < args.min_usd:
            continue

        move = after - before
        direction = 1 if move > 0 else -1
        with_move = in_window[in_window["pushes_up"] == (direction == 1)]
        by_wallet = in_window.groupby("proxy_wallet")["usd"].sum()

        def price_later(hours):
            later = when + pd.Timedelta(hours=hours)
            return price.loc[later] if later in price.index else np.nan

        def kept(later_price):
            # 1.0 = the whole move was still there, 0 = fully faded,
            # negative = it went past where it started.
            return (later_price - before) / move if not np.isnan(later_price) else np.nan

        p6, p24 = price_later(6), price_later(24)
        jumps.append({
            "condition_id": market["condition_id"],
            "question": market["question"],
            "jump_time": when,
            "window_minutes": args.window_minutes,
            "price_before": round(before, 4),
            "price_after": round(after, 4),
            "move": round(move, 4),
            "direction": "up" if direction == 1 else "down",
            # what the trading looked like
            "usd_volume": round(usd, 2),
            "n_trades": len(in_window),
            "n_wallets": in_window["proxy_wallet"].nunique(),
            "top_wallet_share": round(by_wallet.max() / usd, 4) if usd > 0 else np.nan,
            "share_usd_with_move": round(with_move["usd"].sum() / usd, 4) if usd > 0 else np.nan,
            "hours_before_market_end": round((market_end - when).total_seconds() / 3600, 1),
            # what happened afterwards
            "price_6h_later": p6,
            "price_24h_later": p24,
            "kept_after_6h": round(kept(p6), 3) if not np.isnan(p6) else np.nan,
            "kept_after_24h": round(kept(p24), 3) if not np.isnan(p24) else np.nan,
            "final_yes": final_yes,
            # Did the jump point toward the side that eventually won?
            "pointed_at_winner": (direction == 1) == (final_yes == 1.0),
        })
        skip_until = when + pd.Timedelta(hours=args.cooldown_hours)

    return jumps


def main():
    parser = argparse.ArgumentParser(description="Find price jumps in the collected markets.")
    parser.add_argument("--min-move", type=float, default=0.10, help="smallest move that counts as a jump (0.10 = 10 points)")
    parser.add_argument("--window-minutes", type=int, default=60, help="how fast the move has to happen")
    parser.add_argument("--min-trades", type=int, default=5, help="a jump needs at least this many trades")
    parser.add_argument("--min-usd", type=float, default=500, help="a jump needs at least this many dollars traded")
    parser.add_argument("--cooldown-hours", type=float, default=6, help="after a jump, wait this long before counting another")
    args = parser.parse_args()

    markets = pd.read_csv(MARKETS_FILE)
    all_jumps = []
    for number, (_, market) in enumerate(markets.iterrows(), start=1):
        if number % 250 == 0:
            print(f"  checked {number} of {len(markets)} markets, {len(all_jumps)} jumps so far", flush=True)
        trades = load_trades(market["condition_id"])
        if len(trades) < 50:
            continue
        all_jumps.extend(find_jumps_in_market(market, trades, args))

    jumps = pd.DataFrame(all_jumps)
    jumps.to_csv(JUMPS_FILE, index=False)

    print(f"Looked at {len(markets)} markets and found {len(jumps)} jumps.")
    if jumps.empty:
        return
    print(f"  Markets with at least one jump: {jumps['condition_id'].nunique()}")
    print(f"  Typical jump size: {jumps['move'].abs().median() * 100:.0f} points")
    held = jumps["kept_after_24h"].dropna()
    if len(held):
        print(f"  Still mostly there a day later (kept half or more): {(held >= 0.5).mean() * 100:.0f}% of {len(held)}")
    print(f"  Pointed at the eventual winner: {jumps['pointed_at_winner'].mean() * 100:.0f}%")
    print(f"Saved to {JUMPS_FILE}")


if __name__ == "__main__":
    main()
