# Experimental protocol

Written and committed before any calibration, test or forward-period data was scored. Later changes are listed
under "Deviations" with the reason; the git history shows the order of events.

## Task
At decision time `t`, forecast the visible-book cost `C_s(t+h, q)` in basis points of a hypothetical marketable
order with `q = Q / mid(t)`, for each notional `Q` and side `s`. Definitions: `docs/mathematics.md`.

| | High-frequency (primary) | Hourly (separate protocol) |
|---|---|---|
| Source | Tardis free first-of-month days, Coinbase spot L2 updates and trades | Zenodo 10600374, 6 venues, 2022 |
| Grid / decision stride | 1 s / 5 s | 1 h / 1 h |
| Horizon | 30 s (secondary 5 s, 60 s) | 1 h |
| Context | 64 samples | 24 samples |
| Notionals (USD) | 10k, 100k, 500k | 1k, 10k, 50k (USDT) |
| Assets | BTC, ETH; **SOL reserved** | BTC, ETH; **XRP reserved** |

Splits are in `configs/local.yaml`. Metrics from the two datasets are never pooled.

## Rules
1. Train fits parameters and scalers. Validation chooses hyperparameters, early stopping and the deployed model.
   Calibration fits conformal corrections and abstention/drift thresholds. Test and forward are scored once per
   released model set by `scripts/predict.py`, which refuses to run without `artifacts/selection_<dataset>.json`.
2. A decision is admissible if its full context and its target-time book are valid, contiguous and inside the split.
3. Unfillable targets are missing for that size and side only. Coverage is reported. Nothing else is filtered.
4. The reserved asset is never used for training, pretraining, tuning, scalers or thresholds. Few-shot adaptation
   uses only its `adapt` days, which precede its test days.

## Metrics
- **Primary:** pinball loss in bps averaged over quantiles 0.05/0.50/0.95, then averaged with equal weight over
  asset x size x side cells.
- Secondary: MAE of the median (same cell weighting). Also RMSE, correlation, interval coverage and width.
- Intervals target 90% coverage.

## Comparisons
Paired block bootstrap on identical decisions: 1000 resamples of session-hours (HF) or venue-days (hourly). The
HF test period has only 4 calendar days (3 more forward), so intervals reflect within-day variation; results are
also shown per day, and no claim is made about a population of days beyond sign consistency.
The reference comparator is the best *statistical* baseline on validation.

## Deployment choice (declared in advance)
Among models whose validation primary metric is within 1% of the best, pick the one with the lowest native
single-row p50 latency.

## Calibration settings (declared in advance)
CQR alpha 0.1; rolling window 1000 matured scores; ACI gamma 0.01; DtACI gammas 0.001..0.128 (doubling), sigma
1/1000. Outcomes enter only after they mature. Abstention: interval width above its 95th calibration percentile,
or drift distance above its 99th.

## Execution study (declared in advance)
Parents arrive every 10 minutes on test days, both sides, $1M over 5 minutes in 10 slots of 30 s, so a base slice
is $100k. Policies: immediate, time-sliced, and the same tilt rule driven by the trailing mean, the best
statistical forecast, the selected ML forecast, and the ML forecast with interval weighting and abstention.
kappa = 1. Main metric: visible liquidity cost and implementation shortfall versus arrival mid, paired against
time slicing. Main scenario: 100 ms latency. Fees are hypothetical and reported separately.

## Deviations
1. **2026-12-24, before any HF test data was scored.** Tardis' free data-transfer quota ran out (HTTP 429, retry after 30
   days). Unavailable: BTC 2026-04-01 (test), the three forward days, and SOL except 2026-01-01. Consequences:
   - Test keeps ETH on 2026-04-01 without BTC. No replacement day was chosen after seeing results.
   - The forward period is instead recorded live on 2026-12-24 from Coinbase's public feed. It is one part of one day.
   - The recording includes SOL, which is scored as a second zero-shot sample (`reserved_forward`). All recorded sessions of at least
     30 minutes are used.
   - Zero-shot transfer on historical data uses SOL on 2026-01-01 only. Few-shot adaptation uses its first hours (up to 06:00 UTC) and is
     tested from 07:00 on. This tests adaptation within a day, not across months.
2. **2026-12-24, after hourly test data had been scored, before any high-frequency (HF) test data was scored.** A code audit by a separate AI
   agent found no look-ahead, but the following problems. All fixes were made without looking at HF test data.
   - *Baselines were too weak.* A decayed mean of past costs with a tuned half-life was added, and every simple baseline now chooses
     between multiplicative and additive residual intervals on validation. For HF this happened before selection. For the hourly study
     it is **post hoc**: the baseline is labelled as such, its half-life and interval type were still chosen on validation, and the
     frozen hourly selection is unchanged.
   - *Calibration.* Online calibrators were seeded with another instrument's scores; each now starts from its own, and unseen assets
     from a time-ordered pool. Lower and upper bounds now have separate corrections at alpha/2 (previously one shared correction,
     which could inflate the upper bound without limit). ACI gamma is 0.005 per tail, levels are capped at 0.25 per tail, and the DtACI
     beta was 1/(n+1) too low. Hourly calibration results were recomputed; they are therefore not blind.
   - *Bootstrap blocks* are clock hours (HF) and dates (hourly) shared by all assets and venues, not one block per asset.
   - *Tilt policies* compare the forecast with the current cost of the same order size (one base slice).
   - *Selection* can no longer be repeated once test predictions exist.
3. **2026-12-24, before scoring.** The forward recording has two sessions of 60 and 180 minutes. The second lost its connection 14
   times, about 70 minutes in total. The recorder did not mark outages, so an empty book was inserted after the last update
   before each one (`scripts/repair_recording.py`). Those periods are excluded by the normal validity rule.
4. **2026-12-24, after scoring.** `scripts/calibrated_comparison.py` compares the deployed model, LightGBM and the decayed mean with ACI applied
   to each, and compares medians alone. It is **post hoc**: it was added because the baseline's raw coverage was poor on forward data. It selects
   nothing. It weakens the main result, so it is reported next to it.
5. **2026-12-24, before the November data was downloaded or scored.** Ten contiguous Coinbase days, 2026-11-01 to 2026-11-10, became
   available through a Tardis trial (`configs/nov2026.yaml`). They are a second, out-of-time test of the models already frozen in
   `artifacts/selection_hf.json`. Rules fixed now:
   - Nothing is retrained, tuned or selected on these days. All ten days are used; a day is dropped only if its files are unusable, with the reason given.
   - Primary comparison: deployed `lstm-s1` against `decayed_mean`, pinball loss, **both with ACI**, on BTC and ETH. This is the
     comparison that was post hoc in deviation 4 and is declared in advance here.
   - Secondary: raw quantiles, medians alone, LightGBM, coverage, and SOL as zero-shot transfer.
   - Uncertainty: bootstrap over whole days, since there are now ten, plus the number of days each model wins. Results are shown per day.
   - Data checks before scoring look only at gaps, validity and fillability, never at forecast errors.
   - The result is reported whichever way it goes. If these days are later used for training or tuning, they stop being a test set.
6. **2026-12-24, before training or scoring.** *Do more training coins help on unseen coins?* (`scripts/multicoin.py`.) Added because the model
   had no advantage on SOL. It does not change the deployed model.
   - **Data:** nine more Coinbase coins from the same Tardis trial. Every third name in alphabetical order (BCH, LINK, XLM) is held out,
     together with SOL. Training adds ADA, AVAX, DOT, HBAR, LTC and SUI for 1 to 6 November to the original BTC/ETH days; 7 November is validation.
   - **Models:** three seeds of the LSTM with its existing tuned settings (`multi`). Control `recent`: the same with BTC/ETH from the same November days, to separate
     newer data from more coins. `base` is the existing three-seed LSTM. Early stopping uses the loss relative to mean cost.
   - **Primary:** `multi` against `base` on SOL, BCH, LINK and XLM, 8 to 10 November, pinball loss with ACI on both, averaged over seeds.
     Each coin x size x side cell counts equally, relative to the decayed mean's loss there. Only 10k and 100k orders: 500k costs several
     per cent in most of these coins, which was seen in the data checks. 500k is reported separately.
   - **Secondary:** against the decayed mean and `recent`; BTC/ETH on the same days (does it do harm?); the trained coins; raw quantiles and medians.
   - **Second check:** SOL, XRP and DOGE on ten December days from another recorder (Crypto LOB Stream). It stores batched net changes, so update counts differ
     from Tardis. That difference was measured before training and is mixed up with the coin effect there.
   - **Limits known in advance:** three primary test days, so intervals use clock-hour blocks and do not describe other periods. SOL and BTC/ETH on 8 to 10 November were already
     scored with `base`. BTC/ETH from 1 to 7 November now train `recent`, so they are not a test for that model.
7. **2026-12-24, before training or scoring.** *Do Binance trades add information that Coinbase's own book does not have?* (`scripts/crossvenue.py`.) Added after the
   November result showed only a small gain over the decayed mean. It does not change the deployed model.
   - **Data:** Binance's official aggregate trades, BTCUSDT and ETHUSDT, USD-M futures and spot, for every day of the existing splits and 1 to 10 November 2026. 24 inputs: returns, traded value and
     signed imbalance over 5, 30 and 300 s, volatility over 60 and 300 s, and the price gap to Coinbase less its five-minute mean.
   - **Delay:** Binance gives event time, not receipt time, so each row uses only trades at least one second old. A leakage test checks this. Real delay could still be longer.
   - **Models:** the LSTM with its existing tuned settings, three seeds, with (`xv`) and without (`ctl`) the new inputs. Same days, decisions, seeds and stopping rule. The settings were
     tuned without the new inputs, which if anything favours `ctl`.
   - **Primary:** `xv` against `ctl` on BTC and ETH, 1 to 10 November, pinball loss with ACI on both, averaged over seeds, bootstrap over whole days. The new inputs count as useful
     only if the whole 95% interval is below zero.
   - **Secondary:** both against the decayed mean; raw quantiles and medians; the tenth of decisions after the largest five-second Binance futures moves; the original test days.
   - **Limits known in advance:** both test periods were already scored with the deployed model, though never with these inputs. One result here is one of several experiments on the November days.
8. **2026-12-24, before training or scoring.** *Do many consecutive training days help, and does the Binance gain repeat?* (`scripts/moredays.py`.) The Binance inputs met the
   rule of deviation 7 (-0.38% [-0.59, -0.19]), but by seed the change was +0.13%, -0.11% and -1.15%, so one training run carries it and the interval does not show that. This is the repeat.
   - **Data:** Coinbase BTC/ETH from one recorder (Crypto LOB Stream) for training and testing, on the 70 days with all files. Training 30 August to 18 October 2026 (44 days), validation 19 to 24
     October, calibration 25 to 30 October, test 7 to 23 December (14 days, all kept, invalid seconds excluded by the usual rule). Only validity was looked at.
   - **Models:** the tuned LSTM settings, 300,000 samples per epoch, at most 12 epochs. `dense`: all 44 days, five seeds. `xv`: the same plus the 24 Binance inputs, five seeds.
     `sparse`: 12 evenly spaced days, three seeds. The decayed mean is refitted on the 44 days and tuned on the same validation days.
   - **Primary, two questions:** (a) `dense` against the refitted decayed mean; (b) `xv` against `dense`. Pinball loss with ACI on all, averaged over seeds, bootstrap over whole days.
     For (b) the inputs count as useful only if the whole interval is below zero **and** at least four of five seeds improve.
   - **Secondary:** `dense` against `sparse`; the deployed model, which was trained on the other recorder; raw quantiles, medians, coverage, each coin and day.
   - **Limits known in advance:** one season for training, a five-week gap before the test, and December holidays in the test.
9. **2026-12-24, before scoring the new model on our recording.** *Switching the live BTC/ETH model* (`scripts/release_live_model.py`). The user approved serving the 44-day model of
   deviation 8 in Live mode. The seed is the one with the lowest validation loss (`lstm-dense-s1`), not chosen on test data. The app uses yet another recorder (our own Coinbase feed), so the
   model must first pass a check on our two recorded sessions of 24 December, BTC and ETH, with ACI on all models:
   - its pinball loss is at most 1% above that of the deployed `lstm-s1`, and its 90% interval coverage is between 88% and 92%;
   - its ONNX output agrees with PyTorch in Python and in the native engine within a relative error of 1e-3.
   If it fails, nothing is switched. The sessions total about three usable hours and were already scored with `lstm-s1`, so this is a safety check, not evidence that the model is better.
   The study's frozen selection, the historical forecasts shown in the app, and SOL keep `lstm-s1`.
10. **2026-12-24, after all of the above, following the final audit.** All of this is **post hoc**; the audit had already computed the main number independently, so it confirms and does not test.
   - *Stronger baseline* (`scripts/per_asset_baseline.py`). The decayed mean shared one half-life and one set of interval offsets between BTC and ETH. Refitting it per asset on the same training days, and choosing on
     the same validation days, makes it stronger. The 44-day result is now quoted against this baseline, and the gain is broken down by asset and order size. The declared result of deviation 8 stays on record.
   - *Live model.* The release check of deviation 9 did not look at how often the new model abstains. It marks most BTC forecasts on our own feed as unreliable. Live BTC and ETH use `lstm-s1` again;
     the 44-day model is an unserved candidate. The release check now also requires that the candidate abstains on at most 20% of decisions for every asset, and never switches the served model by itself.
   - *Correction to deviation 8.* The 44 training days are not consecutive. They form three periods: 30 August to 4 September (6 days), 7 to 12 September (6) and 17 September to 18 October (32). The days between are missing at the source.
11. **2026-12-24, post hoc.** The per-asset baseline of deviation 10 is also computed for the first test, the live sample and November (`scripts/per_asset_main.py`), with stored model forecasts, offsets from training days and
   settings from validation days. An auditor had already seen that the first test and November barely change, so this confirms and does not test. The result is reported next to the declared comparisons whichever way it goes.
   The experimental 44-day model can be switched on by hand in Live mode. It is off at every start.
