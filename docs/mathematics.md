# Mathematics

Notation: best bid/ask `b, a`; their sizes `Vb, Va`; midpoint `m = (a+b)/2`; samples are taken on a receipt-time
grid, and row `t` contains exactly the events received at or before `t`.

## Fixed point
Prices and quantities are int64 multiples of 1e-8. Book keys therefore compare exactly, and `sum(price * qty)` is
accumulated in 128-bit integers, so a VWAP involves one rounding, at the final division. Timestamps are int64
microseconds.

## Visible-book liquidity cost (the target)
For taker side `s` (+1 buy, -1 sell) and base quantity `q`, walk the opposite side from the touch until `q` is
filled:

    VWAP(t,q) = sum_i p_i x_i / q,   x_i = min(size_i, q - sum_{j<i} x_j)
    C_s(t,q)  = 1e4 * s * (VWAP(t,q) - m_t) / m_t        [bps]

- `C >= half the spread` for an uncrossed book, so `log C` is defined. Values are floored at 1e-4 bps before logs.
- If recorded depth is less than `q`, the cost is **missing**. No unseen depth is assumed.
- The label for a decision at `t` with notional `Q` is `C_s(t+h, Q / m_t)`: quantity is fixed at decision time. The
  engine emits it at `t+h`, from a ring of past midpoints, so a label physically cannot exist earlier.
- It excludes fees, hidden liquidity and the market's reaction.

## Features (schema version 1)
| Group | Definition |
|---|---|
| Spread | `log(1e4 (a-b)/m)`; deviation from its 60-sample mean; 60-sample coefficient of variation |
| Imbalance | `(Vb-Va)/(Vb+Va)` at the touch and over 5, 10, 25 levels |
| Microprice | `(a Vb + b Va)/(Vb+Va)`, as bps from mid |
| Returns | `1e4 log(m_t/m_{t-n})`, n = 1, 5, 30, 300 |
| Depth | `log(1 + USD resting within 1/5/10/25 bps of mid)` per side; touch size over 10-level size |
| Order flow imbalance | event-level, below; 1/10/60-sample sums over 60-sample mean touch size, signed log |
| Trades | count over 1/60 samples; signed aggressor notional over 1/10/60 samples |
| Volatility | `0.5 log(mean r^2 + 1e-4)` over 10/60/300 samples; lag-1 autocorrelation over 60 |
| Cost | `log C` now, and logs of its 60- and 300-sample means, for all six (size, side) pairs |
| State | book-update count, seconds since the last update, UTC time-of-day sine and cosine |

**Order flow imbalance** (Cont, Kukanov & Stoikov): for successive best quotes,

    e_n = 1{b_n >= b_{n-1}} Vb_n - 1{b_n <= b_{n-1}} Vb_{n-1} - 1{a_n <= a_{n-1}} Va_n + 1{a_n >= a_{n-1}} Va_{n-1}

L2 updates give net size changes, so `e_n` cannot separate cancellations from executions. The hourly dataset has no
event stream; OFI, trade and update features are dropped there rather than approximated.

**Rolling variance** uses the sliding-window Welford update: replacing `x_old` by `x` in a full window of `n`,

    mean' = mean + (x - x_old)/n
    M2'   = M2 + (x - x_old)(x - mean' + x_old - mean)

and the state is recomputed from the window once per `n` updates, which bounds accumulated rounding error.

## Forecast model
All learned models predict quantiles of `log(y / A)`, where `A` is the trailing 60-sample mean cost of the same size
and side. Quantiles are equivariant under monotone maps, so `A exp(q_tau)` is the tau-quantile of `y`. The anchor makes
inputs and outputs scale-free, which is what makes transfer to an unseen asset possible at all. Networks output
`(median, median - softplus(u), median + softplus(v))`, so quantiles cannot cross. LightGBM quantiles are sorted.

**Pinball loss**: `L_tau(y, q) = max(tau (y-q), (tau-1)(y-q))`; the primary metric averages tau = 0.05, 0.5, 0.95.

## Conformal calibration
Scores in log space, one per tail: `E_lo = log lo - log y`, `E_hi = log y - log hi`. Each tail is corrected at level alpha/2 = 0.05, so a
miss on one side never widens the other. Below, alpha is the level of one tail.

- **Static CQR** adds `Q` = the `ceil((1-alpha)(n+1))`-th smallest calibration score. Marginal coverage holds under
  exchangeability, which these series violate; coverage is therefore measured, not assumed.
- **Rolling** recomputes `Q` over the latest 1000 matured scores.
- **ACI**: `alpha_{t+1} = alpha_t + gamma (alpha - err_t)`.
- **DtACI**: experts with different gammas, weighted by `exp(-eta * loss)` with
  `loss(beta, theta) = alpha (beta - theta) - min(0, beta - theta)`, mixed by sigma.

A forecast issued at `t` can update nothing before `t + h`. The published ACI bound assumes immediate feedback and an
unclipped `alpha_t`; we use delayed feedback and clip to [0, 0.25], so no guarantee is claimed.

## Execution accounting
For a parent of quantity `N` arriving at mid `m0`, with child fills `(q_i, vwap_i, mid_i)`:

    shortfall = 1e4 s (VWAP - m0)/m0
              = 1e4/(m0 F) sum s (vwap_i - mid_i) q_i      (liquidity: spread and depth)
              + 1e4/(m0 F) sum s (mid_i - m0) q_i          (timing: drift while waiting)

with `F` the filled quantity. The identity is tested. Fees are separate and never folded into VWAP. Unfilled quantity is
reported, and policies are compared only on parents that both completed.

**Tilt rule** shared by all forecast policies: with base slice `B = remaining / slots left`, trade
`cost_now` is the current cost of one base slice `Q / slots`, the size the forecast refers to.
`B * clip(1 + kappa * w * log(forecast / cost_now), 0, 2)`. `w = 1`, except for the uncertainty-aware policy, where `w` is the
size of the edge relative to the forecast's half-interval, and 0 when the model abstains. The final slot trades whatever is left.
