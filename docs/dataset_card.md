# Dataset card

Sources, credit and terms: [data_licensing.md](data_licensing.md).

## High-frequency: Tardis.dev free samples (primary)
Coinbase spot BTC-USD, ETH-USD, SOL-USD: incremental L2 updates and trades for the first day of selected months, 2024-01
to 2026-04. Free without an API key. A free trial added 1 to 10 November 2026 for these three and nine more coins. Raw files are **not redistributed** (gitignored); each has a manifest with URL,
size, SHA-256 and download time in `data/manifests/`. Splits: `configs/local.yaml`.

- Grid: 1 s in receipt time. Each session is one UTC day; nothing crosses days.
- First-of-month days are not a random sample of days (month-end flows, one is New Year's Day), and there are few of
  them. Conclusions about "typical" days are weak.
- Order side in `trades` is the aggressor.

## 44 days and December tests: Crypto LOB Stream (CC BY-NC-SA 4.0)
Hugging Face dataset `Goooddy/crypto-lob-stream` (doi 10.57967/hf/12530), a third party's recording of Coinbase's public feed. The licence allows non-commercial use with attribution and does not grant the
exchange's own rights. Used for BTC and ETH on 70 days between 30 August and 23 December 2026, and for SOL, XRP and DOGE on ten December days.

- Training days form three separate periods: 30 August to 4 September (6), 7 to 12 September (6), 17 September to 18 October (32). The days between are missing at the source.
- It stores batched net changes, so update counts differ from Tardis.
- The converter drops the last 10 seconds before each reconnection, because the end of the old connection cannot be trusted. All models see the same reduced data.

## Trade inputs: Binance public data (CC BY-NC-SA 4.0 and Binance Vision Dataset Terms 1.1)
Aggregate trades of BTCUSDT and ETHUSDT, spot and USD-M futures. Non-commercial, attribution to Binance Vision, no redistribution. Only event time is given, so rows use trades at least one second old.

## Hourly: Zenodo 10600374 (CC BY 4.0)
"Order Book Data from Six Crypto-Exchanges": hourly top-20 snapshots for 2022, BTC/ETH/XRP vs USDT on Binance, Bequant,
Bitstamp, CEX.IO, Huobi and Kraken. 18 series x 8760 hours. Paper: https://doi.org/10.1002/nem.2266.

Found while validating:
- Prices are stored as float32. A one-cent spread near $43,000 is close to the float32 step ($0.0039), and 359 Binance and
  Huobi books looked locked. Rounding to each venue's tick recovers valid books. Bequant ETH and XRP use one more decimal
  than the other venues; the tick was inferred from the data.
- 1,097 of 157,680 hours have an empty side (more than half on Bequant).
- Only 20 levels exist, so a 50,000 USDT order often cannot be filled on Binance BTC (38% of hours) or on XRP at some
  venues (up to 90%). These targets are missing, not imputed, so errors at that size describe only the deeper hours.
- One snapshot an hour carries no order flow. Features that need events are removed.

## Live: Coinbase Advanced Trade websocket
Public `level2`, `market_trades`, `heartbeats`. No account. The feed's trade `side` is the maker's; the connector flips
it. `scripts/collect_live.py` records bounded sessions in the Tardis schema.

## Not used
FI-2010 is normalised, so execution cost cannot be computed from it, and its licence page could not be verified. Zenodo
18184441 (about 195 GB) is outside the local budget.
