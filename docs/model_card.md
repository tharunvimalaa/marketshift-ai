# Model cards

Both models are for **non-commercial use only**; see [data licensing](data_licensing.md).

| | Model |
|---|---|
| Live mode (all assets), historical forecasts, the study | `hf-lstm-s1` (first card) |
| Experimental candidate: off by default, can be switched on for BTC and ETH in Live mode | `lobstream-lstm-dense-s1` (second card) |

`artifacts/serving.json` holds this choice. If a model file is missing, Live mode shows prices and the order book, says so, and gives no forecasts. Synthetic mode
trains its own small model and works fully.

# `hf-lstm-s1`

| | |
|---|---|
| Task | 5%, 50% and 95% quantiles of visible-book cost in 30 s, for $10k, $100k and $500k, buy and sell |
| Input | 64 one-second samples of 56 engine features (schema 1), raw; scaling is inside the ONNX graph |
| Architecture | LSTM, width 96, 63,618 parameters; ordered-quantile head on `log(cost / trailing mean cost)` |
| Training data | Coinbase BTC-USD and ETH-USD, 12 first-of-month days in 2024; 414,264 decisions (Tardis.dev) |
| Selection | lowest native latency among models within 1% of the best validation loss; seed 1 of 3 |
| Intervals | adaptive conformal calibration (ACI) per order size, side and tail, updated when outcomes mature |

## Measured quality
| | Test | Forward (live, 2026-12-24) | SOL, unseen asset |
|---|---:|---:|---:|
| Pinball loss, bps | 0.0885 | 0.1680 | 0.1347 |
| Against decayed mean, raw | −3.6% | −8.7% | −2.8% |
| Against decayed mean, both calibrated | −1.5% | −1.9% | −0.3% (not distinguishable from zero) |
| 90% interval coverage, raw | 88.5% | 86.7% | 87.3% |
| 90% interval coverage, ACI | 89.9% | 90.0% | 89.8% |

Intervals and more splits: [results.md](results.md). In a second, live SOL sample the model's median was 10.3% less accurate than the
decayed mean. Prefer the decayed mean on assets outside the training set.

## Intended use
Research on liquidity forecasting, and as an input to simulated execution schedules.

## Not for
Live order placement, investment advice, other venues or order sizes, or estimates of total trading cost. The target excludes fees, hidden liquidity
and the market's reaction.

## Known weaknesses
- Raw coverage is 83% for $10k BTC orders, where cost jumps between nearly zero and a full level.
- The model needs 64 valid seconds after a feed gap before it can forecast.
- The anchor is the last minute's mean cost, so forecasts lag right after a jump.
- It abstains when its interval is unusually wide or the market state is unusual. On SOL that rule did not identify worse forecasts.
- **Do not use it on thinly traded coins.** On BCH, LINK, XLM and SOL together the error averaged over the three seeds was 88% above the simple baseline's, with both calibrated. The failure is on BCH, LINK and XLM. A variant trained on six
  more coins fixes this (research report, section 14) but is not deployed.
- Trained on first-of-month days from one year. Retraining cadence was not studied. Without retraining, the small advantage on BTC and ETH was still
  present in November 2026, against a baseline shared by both assets. On December days it had no clear advantage over a baseline fitted per asset.

## Checks
From raw file to uncalibrated forecast, the native process matches the Python pipeline to a relative error of 5e-9 on 17,261 validation decisions (`scripts/verify_native.py`). Both sides run ONNX Runtime; the error against the training
framework is in [results.md](results.md). The API loads only the models
named in its own configuration files, checks feature order and makes a trial forecast. It does not check a file hash, so load only files you trust.

# `lobstream-lstm-dense-s1` (experimental candidate)

| | |
|---|---|
| Difference from the served model | training data only; same inputs, architecture and settings |
| Training data | Coinbase BTC-USD and ETH-USD, 44 days in three periods (30 August to 4 September, 7 to 12 September, 17 September to 18 October 2026); 1,193,775 decisions (Crypto LOB Stream) |
| Licence | the training data is CC BY-NC-SA 4.0: **non-commercial use only** |
| Selection | lowest validation loss of five seeds |

| Pinball loss, both with ACI | 14 December days (mean of five seeds) |
|---|---:|
| Against a decayed mean fitted per asset (post hoc) | −1.2% [−1.5, −1.0] |
| Against the shared decayed mean (declared) | −1.5% [−1.8, −1.2] |
| Against `hf-lstm-s1` | −1.1% [−1.2, −1.0] |

Most of the gain is in $500k orders: 55% from ETH and 26% from BTC. There is none for $10k orders.

**Trying it.** The "Experimental model" switch under the live forecast changes BTC and ETH to this model and labels its forecasts as experimental. The book and context are kept, calibration starts again, and the choice is
forgotten when the server restarts.

**Why it is not the default**

| Share of decisions marked unreliable | BTC | ETH |
|---|---:|---:|
| Our own recording, this model | 78% | 15% |
| Our own recording, served model | 19% | 0.1% |
| December test days, this model | 37% | 2% |

On our own recording (about 2.4 hours of forecasts) its loss was also 0.79% [−1.03, +1.80] above the served model's, so no improvement was shown on the feed the app uses. Before it can be served it needs warning limits
fitted on a longer and more varied period, and a pass of the release check, which now limits the warning rate to 20% per asset.
