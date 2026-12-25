# MarketShift AI

MarketShift was developed locally, starting in November 2026, and published to GitHub in December 2026. Git wasn't used during development, so the commit history begins at publication and doesn't reflect the original timeline.

Forecasts how much it will cost to cross a limit order book shortly from now, with calibrated uncertainty.

A C++20 engine rebuilds order books from exchange updates, computes features and labels, runs the exported model and simulates
execution. Python trains and calibrates the models. A React terminal replays sessions and shows the results of the two main studies.

> **Non-commercial research project.** The code is MIT. Results, charts, simulation files and trained models are for non-commercial use only: see [data licensing](docs/data_licensing.md).

![Market terminal](docs/screenshots/historical-market.png)

**Task.** At time *t*, for buy and sell orders of $10k, $100k and $500k, predict the 5%, 50% and 95% quantiles of the visible-book cost
(in basis points against the midpoint) of filling that order 30 seconds later.

<!-- headline:start -->
Mean pinball loss in basis points; negative differences favour the learned model. Intervals: 95% paired block bootstrap over a few days, so they do not describe variation between days. The comparisons in the last two columns are post hoc, and so is the hourly baseline.

| Study | Period | Decayed mean | Deployed model | Difference, raw quantiles | Difference, both calibrated online | Difference, median only |
|---|---|---:|---:|---:|---:|---:|
| 30 s, Coinbase | test | 0.0918 | 0.0885 (lstm-s1) | -3.6% [-4.1, -3.0] | -1.5% [-2.2, -0.5] | -1.2% [-1.5, -0.8] |
| 30 s, Coinbase | forward | 0.1841 | 0.1680 (lstm-s1) | -8.7% [-11.8, -3.0] | -1.9% [-4.0, -0.2] | -0.9% [-1.8, -0.4] |
| 30 s, Coinbase | reserved asset | 0.1385 | 0.1347 (lstm-s1) | -2.8% [-5.1, -0.5] | -0.3% [-1.5, +0.9] | +1.2% [-0.0, +2.6] |
| 30 s, Coinbase | reserved asset, forward | 0.2271 | 0.2173 (lstm-s1) | -4.3% [-6.6, -0.3] | +5.4% [+4.4, +7.9] | +10.3% [+8.7, +13.7] |
| 1 h, six venues | test | 1.7705 | 1.9616 (lightgbm) | +10.8% [+6.8, +14.6] | +10.7% [+6.9, +14.6] | +11.3% [+8.0, +14.6] |
| 1 h, six venues | reserved asset | 17.4474 | 21.3801 (lightgbm) | +22.5% [+8.5, +46.8] | +7.6% [-7.5, +36.6] | +23.1% [-0.2, +60.5] |
<!-- headline:end -->

Full tables with intervals: [docs/results.md](docs/results.md). Discussion: [docs/research_report.md](docs/research_report.md).
**Main finding.** Recent cost is hard to beat. The model's advantage on assets it was trained on is real but small once both forecasts are
calibrated the same way, and it was not there in every period. Against a baseline fitted for each asset, the deployed model keeps its lead on the first test (-1.5%) and in November (-1.6%), but had no clear advantage on 14 December days (-0.1% [-0.5, +0.2]).
It does not carry over reliably to a new asset, and at one hour the simple baseline wins.

**Repeated on ten later days.** A second test, declared before scoring, covers 1 to 10 November 2026. On BTC and ETH the frozen model beat the baseline by 1.6%
[1.0, 2.1] with both calibrated online, on 9 of 10 days. On SOL, which it never trained on, it did not.

**More coins make it safer, not much better.** On thinly traded coins the deployed BTC/ETH model fails: its error was 88% above the simple baseline's (mean of three seeds). Training on six more coins removed that
failure on coins the model had never seen. Its gain over the baseline was 1.5% there in November and none in December.

**More days help a little; another exchange does not.** A model trained on 44 days, in three separate periods, had 1.2% [1.0, 1.5] lower error than a decayed mean fitted for each asset, and won on all 14
December test days. More than half of that gain comes from $500k ETH orders; for $10k orders there is none. The comparison is post hoc: against the weaker baseline declared beforehand the figure
was 1.5%. The model is an **experimental candidate, off by default** (a labelled switch in Live mode turns it on), because it marks 78% of BTC forecasts on the app's own feed as unreliable and showed no gain over the served model there.
Adding Binance trades gave a small gain at first that did not repeat.

**Speed.** On an Apple M3 the engine turns 35 million recorded events into features in 4.8 s with two threads (6.0 s with one), and one LSTM forecast takes 173 µs (median). Replaying the book is 23 times faster than an efficient
Python version ([performance report](docs/performance_report.md)).

Please read [docs/limitations.md](docs/limitations.md) before quoting any number.

## Quick start

Needs a C++20 compiler, [uv](https://docs.astral.sh/uv/) and Node 24. On macOS also `brew install libomp`. No GPU, account or key.

```bash
make setup     # dependencies, including the checksum-verified ONNX Runtime C++ package
make doctor    # what this machine can do
make demo      # synthetic data end to end (about 25 s after setup), then http://127.0.0.1:8000
```

Synthetic results are labelled as such in the UI and never mixed with real ones.

To repeat the 30-second study you need Coinbase order book data from Tardis.dev. Its terms restrict that data, including machine-learning use and redistribution, so read them and get any permission you need. The downloader asks you
to confirm this first:

```bash
MARKETSHIFT_TARDIS_COINBASE_PERMISSION=yes make download
make prepare baselines train
scripts/run_hf_study.sh     # freezes model selection, then scores test data once
scripts/run_ablations.sh && make pretrain benchmark report
```

### Using your own Tardis key

You do not need a key to run the app, the demo or Live mode, or to download Tardis's free samples (the first day of each month). A key is only for other days, and your plan must cover them.

1. Copy the example file: `cp .env.example .env`
2. In `.env`, remove the `#` in front of `TARDIS_API_KEY=` and put your key after the `=`.
3. See what would be downloaded, then remove `--dry-run` to download it:

```bash
MARKETSHIFT_TARDIS_COINBASE_PERMISSION=yes .venv/bin/python scripts/download_data.py --profile nov2026 --which tardis --dry-run
```

This example is ten days of BTC, ETH and SOL, about 9 GB. Add `--day 2026-11-01` to get a single day. Setting the first variable to `yes` confirms that you have read Tardis's terms and may use the data this way.
The key is sent to Tardis only and is never logged. Git ignores `.env`; do not commit it or paste your key into an issue.

## How it fits together

```
exchange updates -> C++ decoder -> order book -> features + matured labels -> Python training
                                       |                                            |
                                       v                                        ONNX export
                             C++ execution simulator <- calibrated forecasts <- model inference
```

| Path | Contents |
|---|---|
| `cpp/` | engine, simulator, inference, bindings, tests, benchmarks |
| `src/marketshift/` | data, models, calibration, evaluation, API |
| `frontend/` | terminal |
| `scripts/` | one script per pipeline step; `make help` lists the commands |
| `docs/` | [architecture](docs/architecture.md), [mathematics](docs/mathematics.md), [protocol](docs/experimental_protocol.md), [engine](docs/cpp_engine.md), [performance](docs/performance_report.md), [model card](docs/model_card.md), [dataset card](docs/dataset_card.md), [data licensing](docs/data_licensing.md), [literature](docs/literature_review.md), [limitations](docs/limitations.md), [blog](docs/technical_blog.md) |

## What keeps the results honest

- Splits are chronological and were fixed before training. Test data stays locked until model selection is written to disk.
- Labels come out of the engine only when they mature. Calibrators learn an outcome 30 seconds after the forecast, not at once.
- A separately written Python engine must match the C++ one, and a naive book must match the fast one, event by event.
- Comparisons are paired and use a block bootstrap, over session-hours in the first study and over whole days in most later ones.
- Baselines are tuned, and negative results are reported.

## Models

Two trained models are in `artifacts/onnx/`: the deployed LSTM and the experimental 44-day model, which a switch in Live mode turns on. Models that used Binance data are not shared. The [model card](docs/model_card.md) describes both.

## Later experiments

| Experiment | Command |
|---|---|
| More coins | `scripts/multicoin.py --help` |
| Binance trades | `scripts/crossvenue.py --help` |
| 44 days | `scripts/moredays.py --stage train`, then `--stage score` |
| Baseline fitted per asset | `scripts/per_asset_baseline.py`, `scripts/per_asset_main.py` |

## Scope

Research software. It places no orders, connects to no account and is not investment advice. The API listens on localhost only.

## Licence

Code: MIT. Results and trained models: non-commercial use only. Market data belongs to its providers and is not included. Sources, credit and terms: [data licensing](docs/data_licensing.md). Papers this builds on: [references](docs/research_report.md#20-references).
