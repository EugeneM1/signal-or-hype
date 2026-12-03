"""
signal-or-hype, stage 1: collect the raw data.

What this script does, in plain English:
  1. Asks Polymarket for a list of FINISHED markets (so we know who won).
  2. For each market, downloads every trade: who traded (wallet), when,
     which side, at what price, and how big.
  3. Saves everything as CSV files in a folder called "data".

Run it from the Terminal:
    python3 collect.py                # small first run (10 markets)
    python3 collect.py --markets 200  # bigger run later

It is safe to stop and re-run. Markets already downloaded are skipped.
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime, timedelta, timezone

import requests

# Where the data comes from. Both are public and need no account or key.
MARKETS_URL = "https://gamma-api.polymarket.com/markets/keyset"
TRADES_URL = "https://data-api.polymarket.com/v2/trades"

HEADERS = {"User-Agent": "signal-or-hype research script", "Accept": "application/json"}

DATA_DIR = "data"
TRADES_DIR = os.path.join(DATA_DIR, "trades")
MARKETS_FILE = os.path.join(DATA_DIR, "markets.csv")

TRADE_COLUMNS = [
    "timestamp", "proxy_wallet", "side", "outcome", "outcome_index",
    "price", "size", "token_id", "transaction_hash",
]
MARKET_COLUMNS = [
    "condition_id", "market_id", "question", "slug",
    "outcome_0", "outcome_1", "token_0", "token_1",
    "winner_index", "winner", "volume",
    "start_date", "end_date", "closed_time",
    "n_trades", "hit_trade_cap",
]


class ApiError(Exception):
    """The server answered, but with an error we should not retry."""


def get_json(url, params, tries=4):
    """Ask a URL for data and return the parsed answer.

    If the server is busy (or the internet hiccups) we wait and try again,
    waiting a little longer each time.
    """
    for attempt in range(tries):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=30)
        except requests.RequestException as error:
            wait = 2 ** attempt
            print(f"    connection problem ({error.__class__.__name__}), retrying in {wait}s")
            time.sleep(wait)
            continue

        if response.status_code == 200:
            return response.json()

        if response.status_code in (429, 500, 502, 503, 504):
            try:
                wait = float(response.headers.get("Retry-After", 2 ** attempt))
            except ValueError:
                wait = 2 ** attempt
            print(f"    server busy (code {response.status_code}), retrying in {wait:.0f}s")
            time.sleep(wait)
            continue

        raise ApiError(f"{url} answered {response.status_code}: {response.text[:300]}")

    raise ApiError(f"gave up on {url} after {tries} tries")


def parse_market(raw):
    """Turn one raw market from the API into a clean row, or None to skip it.

    We keep only markets with exactly two outcomes that clearly resolved
    (one side paid about $1, the other about $0).
    """
    try:
        outcomes = json.loads(raw.get("outcomes") or "[]")
        prices = [float(p) for p in json.loads(raw.get("outcomePrices") or "[]")]
        tokens = json.loads(raw.get("clobTokenIds") or "[]")
    except (ValueError, TypeError):
        return None

    if len(outcomes) != 2 or len(prices) != 2 or len(tokens) != 2:
        return None
    if not raw.get("conditionId"):
        return None

    if prices[0] >= 0.99 and prices[1] <= 0.01:
        winner_index = 0
    elif prices[1] >= 0.99 and prices[0] <= 0.01:
        winner_index = 1
    else:
        return None  # not cleanly resolved (still open, voided, or 50/50)

    return {
        "condition_id": raw["conditionId"],
        "market_id": raw.get("id", ""),
        "question": (raw.get("question") or "").strip(),
        "slug": raw.get("slug") or "",
        "outcome_0": outcomes[0],
        "outcome_1": outcomes[1],
        "token_0": tokens[0],
        "token_1": tokens[1],
        "winner_index": winner_index,
        "winner": outcomes[winner_index],
        "volume": raw.get("volumeNum") or 0,
        "start_date": raw.get("startDate") or "",
        "end_date": raw.get("endDate") or "",
        "closed_time": raw.get("closedTime") or "",
    }


def time_windows(days_back, window_days=30):
    """Split the last N days into 30-day chunks, oldest first."""
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days_back)
    windows = []
    while start < now:
        end = min(start + timedelta(days=window_days), now)
        windows.append((start, end))
        start = end
    return windows


def fetch_markets(how_many, min_volume, max_volume, days_back):
    """Get a list of finished, cleanly resolved, two-outcome markets.

    We take a similar number of markets from each 30-day stretch, so the
    data is spread across time instead of bunched into one month. That
    matters later: a trader's track record can only use markets that
    finished BEFORE the moment we are judging.
    """
    windows = time_windows(days_back)
    per_window = -(-how_many // len(windows))  # divide, rounding up
    fmt = "%Y-%m-%dT%H:%M:%SZ"

    markets = []
    seen = set()
    for window_start, window_end in windows:
        params = {
            "closed": "true",
            "limit": 100,
            "volume_num_min": min_volume,
            "volume_num_max": max_volume,
            "end_date_min": window_start.strftime(fmt),
            "end_date_max": window_end.strftime(fmt),
        }
        taken = 0
        while taken < per_window and len(markets) < how_many:
            page = get_json(MARKETS_URL, params)
            for raw in page.get("markets", []):
                market = parse_market(raw)
                if market and market["condition_id"] not in seen:
                    seen.add(market["condition_id"])
                    markets.append(market)
                    taken += 1
                    if taken >= per_window or len(markets) >= how_many:
                        break
            cursor = page.get("next_cursor")
            if not cursor:
                break
            params["after_cursor"] = cursor
            time.sleep(0.2)
        print(f"  {window_start:%b %Y}: {taken} markets")
        if len(markets) >= how_many:
            break

    return markets


def fetch_trades(condition_id, max_trades):
    """Download every trade for one market, page by page."""
    filters = {"condition": condition_id, "taker_only": "true"}
    params = dict(filters, limit=1000)
    trades = []
    hit_cap = False

    while True:
        page = get_json(TRADES_URL, params)
        trades.extend(page.get("data") or [])

        cursor = (page.get("pagination") or {}).get("next_cursor")
        if not cursor:
            break
        if len(trades) >= max_trades:
            hit_cap = True
            break
        params = dict(filters, cursor=cursor)
        time.sleep(0.15)

    trades.sort(key=lambda t: t.get("timestamp") or 0)
    return trades, hit_cap


def save_trades(path, trades):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for trade in trades:
            writer.writerow({col: trade.get(col, "") for col in TRADE_COLUMNS})


def count_rows(path):
    with open(path, encoding="utf-8") as f:
        return max(sum(1 for _ in f) - 1, 0)


def main():
    parser = argparse.ArgumentParser(description="Download finished Polymarket markets and their trades.")
    parser.add_argument("--markets", type=int, default=10, help="how many markets to download (default 10)")
    parser.add_argument("--min-volume", type=float, default=100_000, help="smallest market size in dollars")
    parser.add_argument("--max-volume", type=float, default=2_000_000, help="largest market size in dollars")
    parser.add_argument("--days", type=int, default=365, help="only markets that ended in the last N days")
    parser.add_argument("--max-trades", type=int, default=200_000, help="stop a market after this many trades")
    args = parser.parse_args()

    os.makedirs(TRADES_DIR, exist_ok=True)

    print(f"Step 1: finding {args.markets} finished markets...")
    markets = fetch_markets(args.markets, args.min_volume, args.max_volume, args.days)
    print(f"  found {len(markets)} markets")
    if not markets:
        print("  Nothing matched. Try a lower --min-volume or a larger --days.")
        return

    print("Step 2: downloading trades for each market...")
    total_trades = 0
    skipped = []
    for number, market in enumerate(markets, start=1):
        path = os.path.join(TRADES_DIR, market["condition_id"] + ".csv")
        label = market["question"][:60]

        if os.path.exists(path):
            market["n_trades"] = count_rows(path)
            market["hit_trade_cap"] = ""
            print(f"  [{number}/{len(markets)}] already have it: {label}")
        else:
            try:
                trades, hit_cap = fetch_trades(market["condition_id"], args.max_trades)
            except ApiError as error:
                # One market the server can't give us shouldn't stop the whole run.
                print(f"  [{number}/{len(markets)}] SKIPPED (server error): {label}")
                skipped.append(market["condition_id"])
                continue
            save_trades(path, trades)
            market["n_trades"] = len(trades)
            market["hit_trade_cap"] = "yes" if hit_cap else ""
            print(f"  [{number}/{len(markets)}] {len(trades):>7,} trades: {label}")
        total_trades += market["n_trades"]

    with open(MARKETS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MARKET_COLUMNS)
        writer.writeheader()
        markets = [m for m in markets if m["condition_id"] not in skipped]
        writer.writerows(markets)

    print()
    if skipped:
        print(f"Skipped {len(skipped)} markets the server could not return.")
    print(f"Done. {len(markets)} markets and {total_trades:,} trades saved in the '{DATA_DIR}' folder.")
    print(f"  Market list: {MARKETS_FILE}")
    print(f"  Trades:      {TRADES_DIR}/ (one file per market)")


if __name__ == "__main__":
    main()
