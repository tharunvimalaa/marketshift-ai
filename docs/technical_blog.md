# I built a liquidity forecaster. The hardest opponent was an average.

*Results are for non-commercial use only; sources and credit: [data licensing](data_licensing.md).*

If you send a large market order, you pay the spread and then some, because you eat through several price levels. That extra cost changes from
second to second. MarketShift tries to predict it 30 seconds ahead, with an honest range around the prediction.

## The setup

A C++20 engine reads raw order book updates from Coinbase, 35 million for one day of Bitcoin, and rebuilds the book. Once a second it writes 56
features: spread, depth, order flow, volatility, and what an order of each size would cost right now. Thirty seconds later it writes what the
order would have cost then. Models learn the link.

Two rules did a lot of work. The label is emitted by the engine only when it exists, so no later join can leak the future. And the live
feed runs the same engine as training, so there is one definition of each feature.

## The average fights back

My first baselines were the usual ones: the last value, a rolling mean, an exponential average. The learned models beat them comfortably. On an hourly data set
LightGBM looked 13% better than the best of them.

Then an audit of the code, by a separate AI agent told to find faults, pointed out that nobody had tuned a decayed mean of past *costs* with sensible intervals. I added it. On the hourly data it beat
every model I had trained; LightGBM is 10.8% worse than it. That result was wrong because of a weak opponent, not a bug.

On the 30-second data the networks survived. The deployed LSTM has 3.6% lower loss than the decayed mean on four held-out days. But the loss scores both the centre and
the width of a forecast, and the baseline's intervals had gone stale. So I gave both the same online calibrator and scored again. The advantage fell to 1.5%.

On Solana, which no model had seen, it vanished. On 14 days in December it was not clear against an average fitted to each coin.

Later I trained on 44 days from another recorder and got a 1.5% gain, declared in advance. A second audit pointed out that my average shared one setting between Bitcoin and Ether. Fitted for each, it closed the gap to
1.2%, and more than half of that came from half-million-dollar Ether orders.

## Calibration did more than architecture

A "90% interval" should contain the outcome 90% of the time. The LSTM's raw intervals managed 88.5%, and less in the live test. A one-off correction from
older data overshot to 92.3%, because the correction itself aged.

Adaptive conformal inference nudges the interval after each hit or miss, and lands at 89.9%. There is a catch that is easy to code wrongly: a
forecast made now cannot be judged for 30 seconds. My calibrator keeps a queue of forecasts waiting for their outcome. Skip that queue and the backtest quietly
sees the future.

The more sophisticated version, which tunes its own step size, did worse here: 86.0%.

## Does it save money?

In a replay, I split $1M orders into ten slices and let the forecast shift volume towards cheaper moments. Slicing cut the liquidity cost from 6.12 to 1.71 basis points. The
forecast cut another 0.027. The simple average would have cut 0.025. And total cost against the arrival price did not improve at all, because the price
drifts by far more than that while you wait.

So: a real effect on the thing I predicted, and no evidence that it makes a better trader.

## Fast, and how to say so honestly

The book went through three designs. A tree of price levels was the reference, a sorted array was faster, and an array indexed directly by price was the fastest by a
wide margin. All three must agree after each event of a random stress test.

I also had a benchmark saying C++ was several thousand times faster than Python. It was meaningless: the Python version was written for clarity and rescans the book on
every event. The [performance report](performance_report.md) compares against Python written to be fast.

## What I would tell myself at the start

1. Spend as long on the baseline as on the model.
2. Score the centre and the spread separately, or you will not know what you won.
3. Have a hostile reviewer read the evaluation before you look at the test set.
4. Write down the negative results. Here they are most of the findings.

Full details: [research report](research_report.md), [limitations](limitations.md).
