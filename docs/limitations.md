# Limitations

## Data
- High-frequency training uses 12 first-of-month days from 2024; validation, calibration and test have two to four days
  each. Bootstrap intervals describe those days, not days in general. A second test adds ten consecutive days (1 to 10 November 2026) and a third 14 days in December 2026.
- The November days were used by several experiments. Each fixed its rules first, but later ones were designed knowing the earlier results.
- The 44-day candidate model is experimental and off by default. It covers three separate periods within two months, its gain was measured on another recorder's data, and about 2.4 hours of forecasts on our own feed were inconclusive.
  It marks most BTC forecasts there as unreliable. Its training data allows non-commercial use only.
- Its 1.2% gain over a per-asset baseline is post hoc, and 55% of it comes from $500k ETH orders. For $10k orders there is no gain.
- The deployed model's lead is not present in every period: against a baseline fitted per asset it was -1.5% on the first test and -1.6% in November, but not clear on 14 December days (-0.1% [-0.5, +0.2]).
- One venue (Coinbase) and two assets at 30 s. The hourly study covers more venues but has no order-flow information.
- The provider's free quota ended before every planned file arrived. Protocol deviation 1 lists the effect: BTC is missing on one
  test day, and transfer to SOL is measured on one day.
- The forward period is under three usable hours of 2026-12-24, the day before a holiday. Liquidity may be unusual. The recording lost its
  connection for about 70 of 240 minutes, so 32 of the 84 simulated forward BTC and ETH orders did not finish: 20 could not start and 12 ran out of valid book.
- Coinbase's public feed shows aggregated price levels. Queue position, hidden size and cancellations versus fills are not visible.

## Target
- The label is the cost of walking the *visible* book. It omits fees, hidden liquidity, latency and the market's reaction. It is not a
  transaction-cost estimate for a real order.
- When the book cannot fill an order the target is missing, so results at large sizes describe the hours that were deep enough.

## Statistics
- Test data were scored once per study, but the author chose the features and the anchor knowing the literature, and the
  hourly study was finished before the high-frequency one.
- The strongest hourly baseline, the hourly calibration rerun and the equal-calibration comparison are post hoc.
- Conformal methods guarantee marginal coverage under exchangeability. Order books violate that. The adaptive
  method's published bound does not cover delayed feedback or clipping, so its coverage here is an empirical finding.
- DtACI undercovers at 30 s (86% on test). The cause was not isolated.
- Coverage is averaged over time. It can still be poor in specific conditions; see coverage by regime.

## Simulation
- Fills come from the recorded book and do not change it. Child orders do not consume liquidity for later ones and nobody reacts.
  This favours large orders and concentrated schedules.
- Only aggressive orders are modelled: no passive fills, queues or rebates.
- Policies are compared on a handful of days. Nothing here is evidence of profitability.

## Engineering
- Latencies were measured on one laptop (Apple M3) on mains power. They exclude the network and the exchange.
- The API has no authentication and is meant for localhost.
- The Docker image was built and tested on arm64 Linux only. The CI workflow has not been run (see `BLOCKERS.md`).
- No accessibility audit was done on the UI beyond keyboard navigation and automated component tests.
