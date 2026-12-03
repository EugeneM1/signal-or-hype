# Test plans

Each test is written down here BEFORE it is run, so the result cannot be shaped after the fact. Results are added underneath once the test has run, whatever they are.

## Test 1: does the model predict the eventual winner better than the market? (run 2 Dec 2026)

Result: no. See "First result" in the README.

## Test 2: can the model tell which jumps will reverse within a day?

Written 2 Dec 2026, before running.

**Question.** After a jump, will the price give back more than half of the move within 24 hours?

**Definition.** A jump has *reversed* if, 24 hours after the jump, less than half of the move is still there (`kept_after_24h < 0.5`). Jumps with no price 24 hours later (the market ended first) are left out. Jumps in the last 24 hours of a market are left out, as in Test 1.

**Split.** Same as Test 1: the test period is the most recent 30% of jumps by time. The model learns only from jumps whose 24-hour outcome was already known before the test period began.

**Forecasts compared, on the same test jumps.**

- A. The average reversal rate from the learning period, used for every jump (knows nothing about the individual jump)
- B. Trading patterns: size of the move, dollars traded, number of wallets, the biggest wallet's share, share of dollars pushing with the move, time left in the market, and how far the new price is from 50 cents
- C. B plus wallet track records: the same wallet columns as Test 1

**Model.** Logistic regression with standardised inputs and default settings, the same as Test 1. No tuning.

**Scores.** Brier score and log loss (lower is better), and AUC (0.5 is a coin flip, 1.0 is perfect). The uncertainty of each gain is measured by re-drawing test markets 2,000 times.

**What counts as success.** C beats B, with the 95% range of the Brier gain entirely above zero. That would mean wallet track records add real information about reversals. B beating A would mean trading patterns alone do.

**Also reported.** Test jumps sorted into thirds by the model's predicted reversal chance, with the real reversal rate in each third.

**Known limits.**

- In quiet markets, the price 24 hours later may simply be the last trade, so "did not reverse" sometimes means "nobody traded".
- Wallet track records still come only from the 3,000 collected markets.
- An early look at 600 markets included rough reversal rates by wallet skill, with no clear pattern. Those markets are part of this data.
- This is the second test run against the same test period. A pass here should be treated as a lead to confirm in the live forward test, not as proof.

**Result (run 2 Dec 2026, once, as planned).**

Learned from 1,720 jumps in 637 markets (41.3% reversed). Tested on 739 jumps in 265 markets (35.0% reversed).

| Forecast | Brier | Log loss | AUC |
|---|---|---|---|
| A. Average reversal rate | 0.2316 | 0.6560 | 0.500 |
| B. Trading patterns | 0.2322 | 0.6567 | 0.534 |
| C. + wallet track records | 0.2299 | 0.6518 | 0.560 |

95% range of the Brier gain: B over A, -0.0058 to +0.0045 (no clear difference). C over B, +0.0003 to +0.0043 (better). C over A, -0.0035 to +0.0071 (no clear difference).

Test jumps sorted by the full model's predicted chance of reversing: the least likely third reversed 30.5% of the time, the middle third 34.6%, and the most likely third 40.1%.

**Reading it.** The stated success condition (C beats B) was met, but only just: the range barely clears zero and the gain is small. The full model does not clearly beat simply using the average reversal rate, partly because reversals were less common in the test period (35%) than in the learning period (41%). Trading patterns alone added nothing.

The direction of the wallet effect is also not the simple "smart money" story. Jumps pushed by wallets with better records were, if anything, slightly MORE likely to reverse, and the model leaned more on the records of the wallets trading against the jump. This needs its own look before any claim is made.

Verdict: a weak lead worth confirming in the forward test. Not a finding yet.
