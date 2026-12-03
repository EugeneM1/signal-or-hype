# signal-or-hype

When a prediction market's odds suddenly jump, is that real information or just hype?

This project builds a model to tell the two apart, using how the jump traded and how accurate the traders behind it have been before. The goal is to test, on events that have not happened yet, whether that read predicts outcomes better than the market's own odds.

**Status: early.** Data collection and jump detection work. The model and the forward test are not built yet. There are no results to report so far.

## The idea

Sometimes a jump means someone knows something. Sometimes it is a crowd piling in, and the price drifts back. The market shows the same thing either way: a number that moved.

Two kinds of evidence might separate them:

1. **Trading patterns around the jump.** How fast it happened, how much money was behind it, how many wallets took part, and whether one wallet did most of it.
2. **Who was trading.** Polymarket trades are public, so each wallet has a track record. A jump driven by wallets that have been right before should mean more than one driven by wallets that are usually wrong.

## How it works

| Stage | What it does | Status |
|---|---|---|
| 1. Collect | Downloads finished Polymarket markets and every trade in them (wallet, time, side, price, size) | Working |
| 2. Find jumps | Rebuilds each market's price over time, finds fast moves, and records what happened afterwards | Working |
| 3. Wallet track records | Scores each wallet's past accuracy, using only what was known before each jump | Not started |
| 4. Model | Predicts whether a jump is real or hype from stages 2 and 3 | Not started |
| 5. Forward test | Locks in predictions on new jumps, waits for outcomes, and compares against the market's odds | Not started |

### What counts as a jump

By default, a jump is a move of 10 points or more in the Yes price within 60 minutes, starting between 5 and 95 cents, with at least 5 trades and $500 behind it. All of these are settings in `find_jumps.py`.

For each jump the script records:

- **Before and after:** the price before the move, after it, and 6 and 24 hours later
- **Trading pattern:** dollars traded, number of trades, number of wallets, the biggest wallet's share, and how much of the money pushed in the direction of the move
- **Outcome:** how much of the move was still there later, and whether it pointed at the side that eventually won

## Running it

You need Python 3.

```
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Collect data (starts small, 10 markets):

```
python3 collect.py
python3 collect.py --markets 500 --days 700
```

Find the jumps:

```
python3 find_jumps.py
```

Output goes to a `data` folder, which is not uploaded to GitHub because the trade files are large:

- `data/markets.csv`: one row per market, with the winning outcome
- `data/trades/`: one file of trades per market
- `data/jumps.csv`: one row per jump

`collect.py` is safe to stop and re-run. Markets already downloaded are skipped.

## Data source

All data comes from Polymarket's public APIs, which need no account or key. Prices are rebuilt from individual trades, because the public price history for finished markets is too coarse to show a jump.

## How it will be judged

A model that looks good on old data proves little, so the test is in two parts:

1. **Past data, split by date.** Train on earlier markets and score on later ones the model never saw.
2. **Forward test.** Record the model's read at the time of each new jump, wait for the market to resolve, and compare its accuracy against the market's own odds.

If it cannot beat the market, that result gets published too.

## Limits

- Only two-outcome markets that resolved cleanly are included.
- A wallet is not the same as a person. One trader can use several wallets.
- In thin markets, one or two wallets can move the price a long way, so some jumps are just a single large order.
- This is a research project. Nothing here is trading advice.
