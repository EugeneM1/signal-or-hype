# signal-or-hype

When a prediction market's odds suddenly jump, is that real information or just hype?

This project builds a model to tell the two apart, using how the jump traded and how accurate the traders behind it have been before. The goal is to test, on events that have not happened yet, whether that read predicts outcomes better than the market's own odds.

**Status: two tests run.** Predicting the eventual winner: the market won. Predicting which jumps reverse within a day: wallet track records added a small, borderline improvement that still needs confirming. Details are below and in PLAN.md. The forward test on live events is not built yet.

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
| 3. Wallet track records | Scores each wallet's past accuracy, using only what was known before each jump | Working |
| 4. Model and test | Predicts whether a jump pointed at the winner, and scores it against the market's own price on later jumps it never saw | Working |
| 5. Forward test | Locks in predictions on new jumps, waits for outcomes, and compares against the market's odds | Not started |

### How a wallet's track record is measured

For every finished market, each wallet's trades are scored as if held to the end: a winning token pays $1 and a losing one pays $0. A wallet's skill is its profit per dollar bet across past markets, with a small-sample adjustment so one lucky bet does not look like skill. When a jump is judged, only markets that had already finished before the jump started are counted, so the model never sees the future.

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

Find the jumps, then score the wallets behind them:

```
python3 find_jumps.py
python3 wallet_records.py
python3 model.py
python3 reversal_model.py
```

Output goes to a `data` folder, which is not uploaded to GitHub because the trade files are large:

- `data/markets.csv`: one row per market, with the winning outcome
- `data/trades/`: one file of trades per market
- `data/jumps.csv`: one row per jump
- `data/jumps_with_wallets.csv`: the same jumps, plus the track records of the wallets on each side

`collect.py` is safe to stop and re-run. Markets already downloaded are skipped.

## Data source

All data comes from Polymarket's public APIs, which need no account or key. Prices are rebuilt from individual trades, because the public price history for finished markets is too coarse to show a jump.

## First result (December 2026)

Data: 3,000 finished Polymarket markets, 7.5 million trades, 2,956 jumps in 1,075 markets.

Test: the model learned from 1,550 jumps before February 2026 and was scored on 739 later jumps in 265 markets. Jumps whose markets had not finished by the start of the test period were left out of training, so no future information leaked in.

| Forecast | Brier score (lower is better) |
|---|---|
| A. Market price as it is | 0.2004 |
| B. Market price, corrected for average overconfidence | 0.2014 |
| C. B plus trading patterns | 0.2024 |
| D. C plus wallet track records | 0.2040 |

None of the additions beat the market's own price. The differences from A to B and B to C are within noise, and adding wallet track records made the forecast slightly worse.

Two things did show up, and both need more work before they mean anything:

- In the test period, jumps pointed at the winner 56% of the time while the market priced them at 60% on average. A simple correction for that did not improve the score.
- An early look at 600 markets suggested jumps pushed by better-performing wallets were right more often. That did not hold up in this test.

What might be holding it back: wallet track records come only from these 3,000 markets, so most wallets' real histories are far larger than what the model sees, and the skill measure is noisy.

## Second result: which jumps reverse within a day? (December 2026)

The plan for this test was written in PLAN.md before it was run.

A jump counts as reversed if less than half of the move is still there 24 hours later. Tested on the same 739 later jumps.

| Forecast | Brier (lower is better) | AUC (0.5 is a coin flip) |
|---|---|---|
| A. Average reversal rate | 0.2316 | 0.500 |
| B. Trading patterns | 0.2322 | 0.534 |
| C. B plus wallet track records | 0.2299 | 0.560 |

Adding wallet track records improved on trading patterns alone by a small margin that just clears the noise. The full model does not clearly beat simply using the average reversal rate. Sorted by the model's predicted chance of reversing, the bottom third of test jumps reversed 30.5% of the time and the top third 40.1%.

This is a weak lead, not a finding. The wallet effect also does not run in the simple "smart money" direction, which needs its own look. The live forward test is the real judge.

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
