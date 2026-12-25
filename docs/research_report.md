# MarketShift: Performance-Optimized Market Microstructure Learning and Adaptive Uncertainty Quantification for Liquidity-Cost Forecasting

Every number here comes from `artifacts/` and appears in [results.md](results.md) or [performance_report.md](performance_report.md).
Results are for non-commercial use only; sources and credit: [data licensing](data_licensing.md). Two figures come from other records: the 3.4% in section 8 from an audit, and the pretraining losses in section 11 from training logs.

This is a project report. It has not been peer reviewed and does not claim novelty or state-of-the-art performance.

## 1. Abstract

We forecast the cost, in basis points, of filling an order of fixed size against the visible order book 30 seconds ahead (Coinbase
BTC and ETH) and one hour ahead (six venues). Forecasts are quantiles, scored by pinball loss. A C++20 engine
rebuilds books from raw updates; the same engine code produces the features offline and live.

On four held-out days, the deployed LSTM has 3.6% lower pinball loss than the strongest statistical baseline, a decayed mean of recent
costs (95% interval 3.0 to 4.1). Much of that gap is interval calibration. When both forecasts pass through the same online
calibrator the advantage is 1.5% (0.5 to 2.2), and for the median alone it is 1.2% (0.8 to 1.5). On an asset never seen in
training, SOL, the advantage after calibration is absent on one day and reversed in a second sample. At one hour, no learned model beats the
decayed mean. Adaptive conformal calibration with delayed feedback keeps coverage between 89.8% and 90.1% of a 90% target in all four
30-second evaluation sets. Forecast-driven order slicing lowers liquidity cost by 0.027 bps relative to equal slicing, and does
not lower implementation shortfall.

Later experiments with rules fixed in advance gave the same picture. The small advantage on BTC and ETH repeated on ten November days (1.6%), and a model trained on 44 days in three separate periods had 1.2%
(1.0 to 1.5) lower loss than a decayed mean fitted per asset on 14 December days. That comparison is post hoc, more than half of the gain is in $500k ETH orders, and $10k orders show none. Training on more coins repaired a severe failure on thinly traded coins without a reliable gain over the baseline, and trades
from a second exchange added nothing.

## 2. Introduction

Large orders pay more than the spread, because they consume several price levels. A trader who knows how that cost will move can choose when
and how much to trade. Most published order-book learning predicts the direction of the midpoint. This project predicts the execution cost
itself, which is observable, positive, persistent and directly useful, and asks how much machine learning adds to simple persistence.

## 3. Research questions

| | Question | Answer |
|---|---|---|
| RQ1 | Do learned models beat tuned statistical baselines? | At 30 s yes, by a small margin that halves after equal calibration and shrinks again when the baseline is fitted per asset. At 1 h no. |
| RQ2 | Do sequence models beat gradient-boosted trees? | On the 30 s test set by 0.8% [0.5, 1.1] for the deployed LSTM, and on SOL by 3.3%. In November not with raw quantiles (+0.9% [-0.2, +2.7]) and by 0.5% when calibrated. Not on the live samples, and not at 1 h. |
| RQ3 | Does self-supervised pretraining help? | No useful gain from any of three objectives (section 10). |
| RQ4 | Do models transfer to an unseen asset? | Not reliably. On SOL the advantage does not survive equal calibration, and on thinly traded coins the BTC/ETH model fails unless other coins are added to training. |
| RQ5 | Can coverage be held under shift with delayed feedback? | Yes on average and in short blocks, with ACI. DtACI undercovers at 30 s. |
| RQ6 | Do better forecasts improve execution? | Liquidity cost improves slightly at low latency. Shortfall does not. |

## 4. Related work

Ahabchane et al. (2024) forecast the slope of the intraday limit order book to reduce transaction costs, and Amaya et al. (2018) measure
liquidity costs from book snapshots; both motivate cost, not price direction, as the target. Cont, Kukanov and Stoikov (2014) relate price
moves to order flow imbalance, which we use as a feature. DeepLOB (Zhang, Zohren and Roberts, 2019) and the study by Briola,
Bartolucci and Aste (2025) cover deep models for midpoint prediction; the latter stresses that forecasting skill need not become
tradable signal, which matches our simulation result. LOBRE (Linna, Baltakys and Kanniainen, 2026) studies transferable book representations with few labels.
Calibration follows conformalized quantile regression (Romano, Patterson and Candès, 2019), ACI (Gibbs and Candès, 2021)
and DtACI (Gibbs and Candès, 2024). The HAR baseline follows Corsi (2009). The [literature review](literature_review.md)
separates what was read in full from what was read as an abstract.

## 5. Market microstructure mathematics

With best quotes `b, a` and midpoint `m`, the features cover spread, multi-level imbalance, microprice, resting depth within fixed distances,
order flow imbalance, signed trade flow, realised volatility and the current cost of each order size. Definitions and the rolling-update formulas are in
[mathematics.md](mathematics.md). Prices and sizes are integers in units of 1e-8, so book keys compare exactly.

## 6. Execution-cost targets

For side `s` and base quantity `q`, walking the opposite side of the book gives an average price VWAP, and

    C_s(t, q) = 1e4 * s * (VWAP(t, q) - m_t) / m_t

The label for a decision at `t` with notional `Q` is `C_s(t+h, Q/m_t)`. Quantity is fixed at `t`, so the future price cannot enter through the order
size. If the visible book is too shallow the label is missing. The engine emits a label only when it matures.

## 7. Dataset methodology

| | 30 s study | 1 h study |
|---|---|---|
| Source | Tardis free samples and our own live recording, Coinbase L2 and trades | Zenodo 10600374, hourly top-20 books, 2022 |
| Training | 12 first-of-month days of 2024 | 2022-01 to 2022-06 |
| Test | 2025-09-01, 2025-11-01, 2026-01-01, 2026-04-01 (ETH only): 120,827 decisions | 2022-10 to 2022-12: 24,690 decisions |
| Forward | live, 2026-12-24: 3,488 decisions | none |
| Reserved asset | SOL: 17,261 decisions on one day, 1,744 live | XRP: 12,361 decisions |

The provider's free quota ran out before all planned files arrived. The affected test day was kept with one asset and the forward days were replaced by a
live recording, before any test data was scored. The recording lost its connection for about 70 of its 240 minutes; those periods are
excluded. Details: [dataset card](dataset_card.md) and deviations 1 and 3 in the [protocol](experimental_protocol.md).

## 8. Native C++ architecture

Gzip files are decoded by a strict parser and merged by receipt time. A book over a tick-indexed array feeds a feature engine that emits 56 features and
matured labels each second. Bindings hand arrays to Python without copying. The same engine serves the live feed and the simulator. A
separate Python implementation, written from the formulas, must agree with it. For about 300 s after a reconnection live features can differ from offline ones, because the live feed trusts the new
snapshot at once and long windows refill; median forecasts then differed by up to 3.4% in the audit. See [cpp_engine.md](cpp_engine.md).

## 9. Machine learning models

All models predict quantiles of `log(y / A)`, where `A` is the trailing 60-sample mean cost. Baselines are persistence, rolling mean and median, EMA,
decayed mean, seasonal median, HAR and ridge regression, each with tuned settings and residual quantiles. Learned models are LightGBM, a
dilated TCN (233k parameters), a transformer (410k) and an LSTM (64k). Networks see 64 samples and cannot output crossed quantiles. Neural models
use three seeds.

Selection used validation data only. Among models within 1% of the best validation loss, the one with the lowest native latency is
deployed: an LSTM. This rule was fixed in advance.

## 10. Self-supervised learning

The transformer was pretrained on the training split without labels, then fine-tuned or used frozen with 1% to 100% of the labelled hours.
Three objectives were compared with random initialisation: masked-block reconstruction, prediction of future activity, and both together.
Scores are validation pinball loss over two seeds; the test split was not used for this study.

**Pretraining did not help in any useful way.**

- With 25% of the labels or more, every fine-tuned variant was within about 0.2% of random initialisation, seed by seed.
- With 1% of the labels, where pretraining should help most, masked and joint pretraining were 1.4% to 2.6% worse. Activity prediction was
  0.9% worse on one seed and 0.8% better on the other.
- Frozen encoders with all labels were 0.35% to 0.5% worse than training from scratch.

The masked objective explains part of this. Its reconstruction loss (0.181) never beat linear interpolation between the visible samples
(0.172), so it did not learn more than local smoothness. Activity prediction did learn something (0.161 against 0.353 for predicting zero), but that
did not transfer into better cost forecasts. Two seeds and six pretraining epochs on one architecture cannot rule out a gain from longer
training or more unlabelled data. The deployed model uses no pretraining.

![Label efficiency by pretraining objective](figures/pretraining_label_efficiency.png)

## 11. Transfer learning

**Zero-shot.** On SOL (2026-01-01), the deployed LSTM has 2.8% lower loss than the decayed mean with raw quantiles (interval 0.5 to 5.1), and 0.3% lower
after equal calibration (interval −1.5% to +0.9%). In the live SOL sample the raw advantage is 4.3%, but after calibration the LSTM is 5.4% *worse* and its median
error is 10.3% worse. LightGBM and the regressions transfer less well: ridge and HAR lose 74% and 46% on the first sample.

**Few-shot.** Fine-tuning with one or two hours of SOL labels made the model worse than leaving it alone (0.134 and 0.133, against 0.126). Six hours
helped slightly (0.125). Training from scratch on six hours gave 0.152. All tests use the same later hours of one day.

## 12. Quantile prediction and calibration

Raw 90% intervals of the LSTM cover 88.5% of test outcomes. Coverage after correction:

| Method | Test | Forward | SOL | SOL forward |
|---|---:|---:|---:|---:|
| Raw | 88.5% | 86.7% | 87.3% | 87.1% |
| Static CQR | 92.3% | 90.3% | 92.7% | 92.6% |
| Rolling window | 89.7% | 89.7% | 89.6% | 90.6% |
| ACI | 89.9% | 90.0% | 89.8% | 90.1% |
| DtACI | 86.0% | 88.9% | 83.1% | 87.7% |

- A static correction from mid-2025 is too wide later: the correction itself goes stale.
- ACI also has the smallest coverage error inside one-hour blocks (0.7 points on test, against 2.9 raw).
- DtACI, designed to choose its own step size, undercovers here. Feedback is delayed and levels are clipped, neither of which the published analysis
  covers. On hourly data it does well, so this is not a general verdict.
- Better coverage did not mean better pinball loss on test: ACI scores 0.0923 and raw 0.0921 (pooled).

![Coverage by regime](figures/hf_coverage_by_regime.png)

**Abstention.** The rule set in advance (interval wider than 95% of calibration intervals, or an unusual market state) abstains on 4.4% of test
decisions, whose median error is about twice that of the rest. On SOL it does not separate good from bad forecasts. The strong
error reduction from ranking by width across all forecasts (0.15 at half retained, against 0.66 at random) partly reflects differences between
order sizes and assets, because relative errors are much larger for small orders.

## 13. Experimental protocol

Splits, metric, selection rule and calibration settings were committed before test data was scored. Comparisons are paired and use a block
bootstrap over clock hours or dates shared by all assets. A code audit by a separate AI agent, done before the 30-second test was scored, found no
look-ahead but did find baselines that were too weak; adding the decayed mean overturned the hourly conclusion, where LightGBM had looked 13.3%
better than the best baseline then available. All deviations are dated in the [protocol](experimental_protocol.md).

Four analyses are post hoc: the decayed mean in the hourly study, the hourly calibration rerun, the equal-calibration comparison in both studies, and the baseline fitted per asset.

## 14. Out-of-sample results

**30 seconds.** Difference from the decayed mean; negative favours the model.

| Set | LSTM, raw | LSTM, both calibrated | LSTM, median only | LightGBM, raw | LightGBM, both calibrated |
|---|---:|---:|---:|---:|---:|
| Test | −3.6% [−4.1, −3.0] | −1.5% [−2.2, −0.5] | −1.2% [−1.5, −0.8] | −2.8% [−3.4, −2.2] | +3.3% [−1.0, +9.7] |
| Forward | −8.7% [−11.8, −3.0] | −1.9% [−4.0, −0.2] | −0.9% [−1.8, −0.4] | −9.0% [−12.1, −3.6] | −1.7% [−3.3, 0.0] |
| SOL | −2.8% [−5.1, −0.5] | −0.3% [−1.5, +0.9] | +1.2% [0.0, +2.6] | +0.5% [−3.0, +3.7] | +3.9% [+2.5, +5.3] |
| SOL forward | −4.3% [−6.6, −0.3] | +5.4% [+4.4, +7.9] | +10.3% [+8.7, +13.7] | −6.0% [−9.3, −2.1] | +4.2% [+2.6, +5.5] |

The large forward gain is mostly explained by the baseline's stale intervals, which cover only 73% there. Differences among neural families are
small: transformer 0.0883, TCN 0.0883, LSTM 0.0888 on test. The sign of the raw advantage holds on each of the four test days.

![30 s leaderboard](figures/hf_leaderboard.png)

**One hour.** The decayed mean scores 1.77 on test; LightGBM is 10.8% worse [6.8, 14.6] and the best neural family 14.6% worse. On XRP LightGBM is 22.5%
worse. With hourly snapshots and no order flow, six months of training data did not teach the models more than recent cost levels already say.

![Hourly leaderboard](figures/hourly_leaderboard.png)

### Ten-day out-of-time test, November 2026

Ten contiguous Coinbase days, 1 to 10 November 2026, were added later as a second test. The models, comparison and day-level bootstrap were
fixed in the protocol (deviation 5) before the data was scored. The deployed LSTM's last training day was 1 December 2024.

- **BTC and ETH:** with online calibration on both sides, the LSTM's pinball loss is 1.6% below the decayed mean [-2.1, -1.0], and lower on 9 of 10
  days. With raw quantiles the gap is 4.2% [-5.8, -2.8]; for medians alone, 1.0% [-1.1, -0.8].
- **SOL, never trained on:** no advantage after equal calibration (+0.8% [-0.2, +1.7]), and worse medians (+2.2% [+1.3, +3.1]).
- **LightGBM** is not distinguishable from the LSTM on raw quantiles (LSTM +0.9% [-0.2, +2.7]) and slightly worse after calibration.

This repeats the pattern of the first test: a small, consistent gain on the trained assets and none on a new one. The ten days are consecutive and from one
venue, so they are not independent draws of market conditions. Daily figures are in [results.md](results.md).

### Training on more coins

Rules were committed before training (protocol deviation 6). Six more coins were added to the training days (`multi`) and the model was tested on coins it had never seen. `base` is
the BTC/ETH model; `recent` has extra November BTC/ETH days instead of extra coins. Losses are with ACI, for 10k and 100k orders.

| Unseen coins | `multi` against `base` | `multi` against decayed mean | `base` against decayed mean |
|---|---:|---:|---:|
| BCH, LINK, XLM, SOL, 8 to 10 November (primary) | -47.5% [-48.8, -46.2] | -1.5% [-2.1, -0.9] | +87.9% [+82.5, +92.9] |
| SOL, XRP, DOGE, ten December days, other recorder | -18.1% [-18.6, -17.6] | +0.3% [+0.0, +0.6] | +22.5% [+21.7, +23.3] |

- The primary hypothesis holds: coin variety repairs a failure. The BTC/ETH model breaks down on thinly traded coins, probably because their costs lie far outside its training range. On SOL,
  which trades more, the change is under 1%.
- Newer data does not explain it: `recent` was 13.2% worse than `base` on the primary test.
- The advantage over the simple baseline is small and did **not** carry over to December. That test also changes the recorder, so the two causes cannot be separated.
- On BTC and ETH the extra coins did no harm at these sizes (-0.7% [-1.5, -0.0] against `base`), but at 500k they were 1.1% worse [+0.4, +2.1].
- Intervals resample clock hours within few days and do not cover differences between periods.

### Binance trades, and more training days

Two experiments, each with rules committed before training (protocol deviations 7 and 8). Losses are with ACI on BTC and ETH.

| Question | Test | Change in loss | Verdict |
|---|---|---:|---|
| Do 24 Binance trade inputs help? (12 training days, 3 seeds) | 1 to 10 November | -0.38% [-0.59, -0.19] | met its rule, but one seed carried it |
| Repeat with 44 training days, 5 seeds | 14 December days | -0.06% [-0.23, +0.05] | **no gain** |
| 44 training days against a decayed mean **fitted per asset** (post hoc) | 14 December days | **-1.2% [-1.5, -1.0]** | better, on all 14 days |
| The same against the decayed mean shared by both assets (as declared) | 14 December days | -1.5% [-1.8, -1.2] | weaker baseline |
| 44 against 12 training days, same period | 14 December days | -0.99% [-1.09, -0.90] | more days help |

- Binance's trade flow adds nothing measurable once there is enough Coinbase data. The first, positive result did not repeat. Its interval covered differences between days but not between
  training runs, which is why the repeat used five seeds.
- More days are the only change in this project that clearly improved the model on assets it was trained on. The gain over the per-asset baseline is small: 0.8% on BTC and 1.7% on ETH.
- **The gain is concentrated.** Orders of $500k in ETH give 55% of it and in BTC another 26%. For $10k orders the model is level with the baseline or slightly worse.
- The per-asset baseline was added after an audit pointed out that one shared fit handicaps it. It is 0.3% [0.2, 0.4] better than the shared one. The declared number stays in the table, but the smaller one is the
  fair summary.
- The 44 days are three separate periods: 30 August to 4 September, 7 to 12 September, and 17 September to 18 October.
- The older deployed model, trained on another recorder in 2024, has **no clear advantage** over the per-asset baseline on these December days (-0.1% [-0.5, +0.2]). Its earlier 0.45% relied on the shared fit.
- On the first test and in November the per-asset baseline is almost identical to the shared one, so the deployed model's lead there stays at -1.5% [-2.2, -0.5] and -1.6% [-2.0, -1.0]. In the live sample it is -1.8% [-3.8, -0.1].
- The 44-day model is a candidate and is **off by default** in the app. On about 2.4 hours of forecasts from our own recording it was 0.79% [-1.03, +1.80] worse than the served model, and its warning rule marked 78% of BTC and 15% of
  ETH decisions as unreliable (served model: 19% and 0.1%). On the December test days the rates were 37% and 2%. Its limits come from six calm October days.
- The training data covers less than two months, and the test includes the days before Christmas.

## 15. Quantitative simulation

Forecasts come from the trained models through PyTorch and Python calibration; the simulator is C++. Orders of $1M are split over five minutes, on 2,002 simulated parents, at 100 ms latency. All policies always finish on test data.

| Policy | Liquidity cost | Against equal slices | Shortfall against equal slices |
|---|---:|---:|---:|
| Immediate | 6.116 | +4.410 [+4.156, +4.727] | +4.410 [+4.156, +4.727] |
| Equal slices | 1.706 | reference | reference |
| Tilt, trailing mean | 1.690 | −0.016 [−0.020, −0.012] | +0.061 [+0.033, +0.095] |
| Tilt, decayed mean | 1.681 | −0.025 [−0.029, −0.021] | +0.054 [+0.022, +0.089] |
| Tilt, ML forecast | 1.679 | −0.027 [−0.031, −0.023] | +0.047 [+0.016, +0.081] |
| Tilt, ML with uncertainty | 1.682 | −0.025 [−0.027, −0.022] | +0.027 [+0.006, +0.052] |

Splitting the order matters; the forecast hardly does. Nearly all of the tilt's saving is available from the decayed mean. Tilting also moved trades to
times with slightly worse prices, so total shortfall rose. Shortfall varies by about 7 bps between parents, which dwarfs these effects. The
saving shrinks with delay and has gone at two seconds. The replayed book does not react to our orders.

## 16. Accuracy-performance analysis

Single-row latency in the native engine, one thread, Apple M3 on mains power:

| Model | Validation pinball | p50 | p99 |
|---|---:|---:|---:|
| LSTM (deployed) | 0.0923 | 173 µs | 183 µs |
| LightGBM | 0.0929 | 186 µs | 207 µs |
| TCN | 0.0922 | 359 µs | 374 µs |
| Transformer | 0.0924 | 801 µs | 832 µs |

The four models are within 0.8% of each other in accuracy and a factor of 4.6 apart in latency, so the choice was about speed. The deployment rule (fastest within 1% of the best) picked the
LSTM. The latencies recorded at selection time were taken in Low Power Mode and are several times higher, but the ranking is the same. At one forecast per second any of the four is fast enough.

C++ and Python calls to ONNX Runtime take the same time, so C++ does not make inference faster; it removes Python from the feature path. PyTorch runs the transformer in 311 µs, 2.6
times faster than ONNX Runtime, so ONNX is not always the quicker choice. Details: [performance report](performance_report.md).

## 17. Ablation results

One feature group at a time was blanked and a TCN retrained with the same two seeds (validation data only, against same-seed controls).

- **Current cost matters most**, yet removing it raises the loss by only 0.35%. The one- and five-minute average costs stay available, so this measures the
  newest reading, not cost history as a whole.
- Returns and volatility (+0.12%), spread (+0.10%) and order flow (+0.05%) add very little.
- Removing depth and imbalance (-0.22%) or activity and time of day (-0.11%) made the forecast slightly *better* on both seeds.

No group is critical, because the groups overlap. With two seeds and differences this small, the order of the minor groups is not reliable. The practical
reading is that recent cost carries most of the signal, which agrees with the strength of the decayed-mean baseline, and that a smaller feature set is worth testing.

## 18. Limitations

The first test covers four days, all the first of a month; the second covers ten consecutive days, and the third 14 days in December. All are on one venue. The intervals describe sampling within those days. The forward sample is
under three usable hours on Christmas Eve. The target ignores fees, hidden size and market reaction. The hourly study was finished before the 30-second one, so its
lessons informed the design. The full list is in [limitations.md](limitations.md).

## 19. Conclusion

Visible liquidity cost is highly persistent, and a tuned decayed mean captures most of what can be forecast. At 30 seconds a small recurrent network adds a
modest improvement on the assets it was trained on, mostly for the largest orders, although not in every period (none was clear in December against a baseline fitted per asset); there is no reliable improvement on a new asset, at one hour, or in total execution
cost. More training days helped (1.0% against 12 days); a new architecture, pretraining and a second exchange did not. Calibration contributes more than architecture, and it works online with delayed outcomes. The most useful lesson is
methodological: apparent wins shrank, reversed or failed to repeat when the baseline received equal care or the experiment was run again with more seeds.

## 20. References

- Ahabchane, C., Cenesizoglu, T., Grass, G., Jena, S. D. (2024). Reducing transaction costs using intraday forecasts of limit order book slopes. doi:10.1002/for.3164
- Amaya, D., Filbien, J.-Y., Okou, C., Roch, A. F. (2018). Distilling liquidity costs from limit order books. doi:10.1016/j.jbankfin.2018.06.009
- Briola, A., Bartolucci, S., Aste, T. (2025). Deep limit order book forecasting: a microstructural guide. doi:10.1080/14697688.2025.2522911
- Cont, R., Kukanov, A., Stoikov, S. (2014). The price impact of order book events. doi:10.1093/jjfinec/nbt003
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. doi:10.1093/jjfinec/nbp001
- Gibbs, I., Candès, E. (2021). Adaptive conformal inference under distribution shift. arXiv:2106.00170
- Gibbs, I., Candès, E. (2024). Conformal inference for online prediction with arbitrary distribution shifts. arXiv:2208.08401
- Henker, R., et al. (2024). Athena: smart order routing on centralized crypto exchanges using a unified order book. doi:10.1002/nem.2266 (hourly dataset)
- Linna, E., Baltakys, K., Kanniainen, J. (2026). LOBRE: transferable limit order book representations for low-data regimes. arXiv:2612.30442
- Romano, Y., Patterson, E., Candès, E. J. (2019). Conformalized quantile regression. arXiv:1905.03222
- Zhang, Z., Zohren, S., Roberts, S. (2019). DeepLOB: deep convolutional neural networks for limit order books. doi:10.1109/TSP.2019.2907260

BibTeX: [references.bib](references.bib).
