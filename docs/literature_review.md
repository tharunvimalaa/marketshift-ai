# Literature review

Compiled 2026-12-24 for MarketShift AI. BibTeX keys refer to `docs/references.bib`.

## How to read this document

- **Access** states what was actually read. "Full text" means the paper's main text (and the appendices named) was read. "Abstract only" means every claim in that entry is limited to the abstract.
- Where the published article was paywalled but a legal open version exists (arXiv, institutional working paper), that version was read. Numbers come from **that** version and may differ from the published article.
- "(background, not from the source read)" marks general knowledge. "(our derivation)" marks reasoning of ours that no cited paper states.
- "Our implementation differs" describes design only. No MarketShift result is reported here.

### Access summary

| # | Paper | Key | Access |
|---|---|---|---|
| 1 | Reducing Transaction Costs Using Intraday Forecasts of LOB Slopes | `ahabchane2024reducing` | Full text of the open working paper (CIRRELT-2021-36); published version: abstract only |
| 2 | Distilling Liquidity Costs from Limit Order Books | `amaya2018distilling` | Abstract only |
| 3 | The Price Impact of Order Book Events | `cont2014price` | Most of the full text (arXiv v3) |
| 4 | Athena: Smart Order Routing | `henker2024athena` | Abstract only |
| 5 | DeepLOB | `zhang2019deeplob` | Full text (arXiv v6) |
| 6 | Deep Limit Order Book Forecasting + LOBFrame | `briola2025deep` | Most of the main text (arXiv v4) and repository README |
| 7 | LOBRE | `linna2026lobre` | Full main text and Appendices A.1-A.6 (arXiv v1); later appendices only in part |
| 8 | Conformalized Quantile Regression | `romano2019conformalized` | Full text and Appendix A (arXiv v1) |
| 9 | Adaptive Conformal Inference | `gibbs2021adaptive` | Full main text (arXiv v3; appendix proofs not read) |
| 10 | Online conformal inference, arbitrary shifts (DtACI) | `gibbs2024conformal` | Full main text (JMLR PDF; appendix proofs not read) |
| 11 | JAX-LOB | `frey2023jaxlob` | Full text (arXiv v1) |
| 12 | HAR-RV | `corsi2009simple` | Abstract only; equations from an open chapter co-authored by Corsi |
| 13 | FI-2010 benchmark dataset | `ntakaris2018benchmark` | Full text (arXiv v5) |
| S | Delayed ACI for multi-step prediction (supplementary) | `dixit2023adaptive` | Delayed-update part of Section 3 only (arXiv v1) |

---

## A. Liquidity and execution costs

### 1. Reducing Transaction Costs Using Intraday Forecasts of Limit Order Book Slopes

Ahabchane, Cenesizoglu, Grass, Jena. *Journal of Forecasting* 43(8), 2982-3008, 2024. <https://doi.org/10.1002/for.3164>

**Access:** Full text of the open working paper CIRRELT-2021-36 (September 2021; appendices not read), <https://www.cirrelt.ca/documentstravail/cirrelt-2021-36.pdf>. The Wiley page refused automated access, so only the abstract of the published version was read. **All details and numbers below are from the working paper.**

**Research problem.** Can forecasts of intraday transaction cost lower the total cost of executing a large order within a day?

**Mathematical foundations.** Cost is the Marginal Cost of Immediacy (MCI), the slope of one side of the book. For the ask side, with $L=10$ levels and midquote $M$:

$$\mathrm{VWAPM}^{A,L}=\ln\frac{\mathrm{VWAP}^{A,L}}{M},\qquad \mathrm{Vlm}^{A,L}=\sum_{l=1}^{L}P^{A,l}Q^{A,l},\qquad \mathrm{MCI}^{A}=\frac{\mathrm{VWAPM}^{A,10}}{\mathrm{Vlm}^{A,10}}$$

The bid side uses $-\mathrm{VWAPM}^{B,10}$. Units are basis points per \$1,000. Execution minimises $\sum_{t=1}^{78}E_0[\mathrm{MCI}_t]D_t^2$ subject to $\sum_t D_t=A$, $D_t\ge 0$, which gives

$$D_t^{*}=A\,\frac{1/\widehat{\mathrm{MCI}}_t}{\sum_{s=1}^{78}1/\widehat{\mathrm{MCI}}_s}.$$

**Methodology.** Snapshots are averaged into 78 five-minute intervals per day. All 78 values for day $d+1$ are forecast at the end of day $d$ (static forecasts) from a rolling 22-day window. Metrics are RMSE, MAPE and realised simulated cost.

**Dataset.** NYSE Level-2 snapshots (ten levels per side), January 2002 to December 2012, from Thomson Reuters Tick History. After filtering: 31.19 billion observations, 2,103 stocks, 2,740 trading days.

**Models.** 22-day average for the same interval; adjusted 22-day average (a regression on that average); AR(1), AR(78) and seasonally adjusted versions; LSTM; GRU.

**Evaluation findings.**
- Cost shows strong intraday and intra-quarter seasonality, and little within-week seasonality.
- Median MAPE, ask / bid: adjusted 22-day average 28.41% / 29.22%; AR(1) 29.23% / 29.62%; 22-day average 32.74% / 33.33%; LSTM 40.45% / 33.82%; GRU 43.02% / 35.92%.
- Median cost of buying \$100M: perfect knowledge \$1.24M; **22-day average \$1.38M**; AR(1) \$1.44M; naive equal split \$1.60M; adjusted 22-day average \$1.77M.
- The model with the best median ask-side MAPE was therefore worse than the naive split on that task. The authors attribute this to a loss mismatch: allocation depends on errors in $1/\mathrm{MCI}$, not in MCI.

**Limitations.** Forecasts are not updated intraday. The book is assumed to recover within five minutes. Hidden orders and other venues are absent. The authors attribute the weak neural results to many parameters and a training window of only 22 days, so this is not evidence against neural models in general. Models use only past costs and timestamps.

**Relevance to MarketShift.** The closest paper to our primary task. It motivates (a) persistence and seasonal averages as serious baselines, (b) separate buy and sell targets, and (c) reporting simulated execution cost alongside forecast loss, since the two rankings can disagree.

**Our implementation differs:** we forecast the visible-book cost of a *fixed notional* at a 30 s horizon (one hour for the hourly dataset), not a ten-level slope a day ahead. We use crypto Level-2 data, forecast quantiles, and record insufficient depth as missing instead of normalising by whatever volume is present.

---

### 2. Distilling Liquidity Costs from Limit Order Books

Amaya, Filbien, Okou, Roch. *Journal of Banking & Finance* 94, 16-34, 2018. <https://doi.org/10.1016/j.jbankfin.2018.06.009> (PII S0378426618301353)

**Access:** Abstract only (read on the RePEc/IDEAS listing). The article is paywalled. The SSRN version (10.2139/ssrn.2660226) refused automated access, and the EFMA 2016 conference copy returned 404.

**Research problem.** Computing ex-ante trading costs at the intraday level from limit order books.

**Mathematical foundations.** Not available from the abstract. No equation is attributed to this paper.

**Methodology.** The abstract says the ex-ante costs are incorporated into price-impact specifications. No further detail was accessible.

**Dataset.** Nearly 500 of the largest traded companies in NYSE ArcaBook.

**Model or algorithm.** Not accessible.

**Evaluation findings (abstract).** Ex-ante costs have non-trivial intraday dynamics, are negatively related to volume and positively related to volatility, and carry relevant information about high-frequency price changes.

**Limitations.** Not assessable from the abstract.

**Relevance to MarketShift.** Supports treating visible-book cost as a quantity worth forecasting, and motivates volume, volatility and time-of-day features.

**Our implementation differs:** our cost definition comes from the project specification (walk the visible book, volume-weighted price against the midpoint) and is **not** claimed to reproduce this paper's measure. We use crypto Level-2 data, not ArcaBook equities.

---

### 3. The Price Impact of Order Book Events

Cont, Kukanov, Stoikov. *Journal of Financial Econometrics* 12(1), 47-88, 2014. <https://arxiv.org/abs/1011.6402>

**Access:** Most of arXiv v3 (April 2011). Section 3.3 (intraday patterns), part of Section 4.1 and the data-processing appendix were not read. The published 2014 version was not read, and its numbers may differ.

**Research problem.** What drives short-horizon price changes: trades, or all order book events?

**Mathematical foundations.** For consecutive best-quote observations $n-1$ and $n$, the event contribution is

$$e_n=\mathbb 1_{\{P^B_n\ge P^B_{n-1}\}}q^B_n-\mathbb 1_{\{P^B_n\le P^B_{n-1}\}}q^B_{n-1}-\mathbb 1_{\{P^A_n\le P^A_{n-1}\}}q^A_n+\mathbb 1_{\{P^A_n\ge P^A_{n-1}\}}q^A_{n-1}$$

$$\mathrm{OFI}_k=\sum_{n=N(t_{k-1})+1}^{N(t_k)}e_n,\qquad \Delta P_k=\beta\,\mathrm{OFI}_k+\epsilon_k,\qquad \beta_i=\frac{c}{AD_i^{\lambda}}+\nu_i$$

$\Delta P_k$ is the mid-price change in ticks and $AD_i$ is average best-quote depth. A stylised book with equal depth $D$ at every level gives $\Delta P=\mathrm{OFI}/(2D)+\epsilon$, i.e. $\lambda=1$, $c=1/2$.

**Methodology.** OLS in half-hour windows on a 10-second grid, then a log-log regression of the impact coefficient on depth. Comparisons with trade imbalance and with traded volume.

**Dataset.** NYSE TAQ, 50 randomly chosen S&P 500 stocks, April 2010 (21 trading days). This is **Level 1** (best quotes only).

**Model or algorithm.** Linear regression.

**Evaluation findings.** Average $R^2$ is 65%. A quadratic term raises it only to 68%. Excluding price-changing events leaves $R^2$ at 35-60% on a subsample. $\lambda=1$ cannot be rejected for 35 of 50 stocks. OFI explains price changes better than trade imbalance or volume.

**Limitations.** The relation is **contemporaneous**: OFI and the price change cover the same interval, so the $R^2$ is not forecasting skill. One month of US equities. The authors note the partial tautology caused by price-changing events.

**Relevance to MarketShift.** Defines the event-based OFI feature. The inverse link between impact and depth supports depth-normalised flow features.

**Our implementation differs:** $e_n$ is computed on Coinbase Level-2 best-quote changes. When computed between sampled snapshots it is an approximation, because several events can fall between two observations, and it is labelled separately. OFI is an input to a *future cost* forecast, not a contemporaneous regressor of price.

---

### 4. Athena: Smart Order Routing on Centralized Crypto Exchanges Using a Unified Order Book

Henker, Atzberger, Vollmer, Scheibel, Döllner, Bick. *International Journal of Network Management* 34(4), e2266, 2024. <https://doi.org/10.1002/nem.2266>

**Access:** Abstract only (Crossref record). OpenAlex lists the article as open access (CC BY-NC), but the publisher returned HTTP 403 to automated requests and no other open copy was found. It should be readable in an ordinary browser.

**Research problem.** Lowering the implicit cost of crypto spot orders by splitting them across centralised exchanges.

**Mathematical foundations.** Not available from the abstract.

**Methodology and algorithm (abstract).** Order books from several exchanges are merged into one unified book whose entries also record the source exchange. A smart order routing algorithm splits an order into slices executed on several exchanges.

**Dataset.** The abstract says only "several centralized crypto exchanges".

**Evaluation findings (abstract).** An evaluation "shows the savings" of the routing algorithm. No magnitude is given.

**Limitations.** Not assessable from the abstract. The spec's study topics on cross-asset characteristics and reproducible data could not be checked.

**Relevance to MarketShift.** Confirms that implicit (depth-based) cost matters in crypto spot markets, which the abstract calls illiquid relative to traditional finance.

**Our implementation differs:** one venue at a time, with no routing and no unified cross-exchange book. We forecast *future* visible-book cost with uncertainty.

---

## B. Deep learning for order books

### 5. DeepLOB: Deep Convolutional Neural Networks for Limit Order Books

Zhang, Zohren, Roberts. *IEEE Transactions on Signal Processing* 67(11), 3001-3012, 2019. <https://arxiv.org/abs/1808.03668>

**Access:** Full text (arXiv v6).

**Research problem.** Predicting short-horizon mid-price direction from raw order book states, without hand-crafted features.

**Mathematical foundations.** The input is $X\in\mathbb R^{100\times 40}$: 100 book states with $\{p_a^{(i)},v_a^{(i)},p_b^{(i)},v_b^{(i)}\}_{i=1}^{10}$. Labels use smoothed mid-prices, with $m_-$ and $m_+$ the means of the previous and next $k$ mid-prices:

$$l_t=\frac{m_+(t)-p_t}{p_t}\ \text{(FI-2010)},\qquad l_t=\frac{m_+(t)-m_-(t)}{m_-(t)}\ \text{(LSE)}$$

and a threshold $\alpha$ gives up / stationary / down. The first two convolutions are related to the micro-price $I p_a^{(1)}+(1-I)p_b^{(1)}$ with $I=v_b^{(1)}/(v_a^{(1)}+v_b^{(1)})$.

**Methodology.** $1\times2$ convolutions with stride $1\times2$ combine price with size and then the two sides. A $1\times10$ filter merges levels. An Inception module covers several time scales, followed by a 64-unit LSTM and a softmax. About 60k parameters.

**Dataset.** FI-2010; and one year (2017) of London Stock Exchange data for five liquid stocks, over 134 million samples, split 6 / 3 / 3 months. LSE inputs are z-scored with the previous five days' statistics.

**Evaluation findings.** FI-2010 Setup 2 F1: 83.40%, 72.82%, 80.35% at $k=10,20,50$. LSE accuracy on the training stocks: 70.17%, 63.93%, 61.52% at $k=20,50,100$. On five stocks not used in training: 68.62%, 63.44%, 61.46%.

**Limitations.** Horizons are in events, not time. The trading simulation trades at mid-price with no transaction costs, and the authors say it is only a relative comparison of models. Targets are classes, with no uncertainty estimate in this paper.

**Relevance to MarketShift.** Source of the level-wise book layout, trailing normalisation that uses only past data, and cross-instrument testing.

**Our implementation differs:** a regression/quantile task on liquidity cost, not direction classification. We use clock-time sampling, prices relative to the midpoint, and compact TCN and transformer models. DeepLOB is not one of our core models and no DeepLOB result is claimed.

---

### 6. Deep Limit Order Book Forecasting (and LOBFrame)

Briola, Bartolucci, Aste. arXiv:2403.09267; published as "Deep limit order book forecasting: a microstructural guide", *Quantitative Finance* 25(7), 1101-1131, 2025. Code: <https://github.com/FinancialComputingUCL/LOBFrame>

**Access:** Main text of arXiv v4 except part of the per-stock discussion in Section 7.2, plus the LOBFrame README. Appendices were not read. The published version was not read.

> **Licence warning.** The LOBFrame README states **CC BY-NC-ND 4.0** (non-commercial, no derivatives). No separate licence file was found at the repository root under the usual names. Do not copy or adapt its code into this repository. Cite it only.

**Research problem.** When does deep learning forecast mid-price changes well, and does a good score mean a usable signal?

**Mathematical foundations.** Labels threshold the raw mid-price change by one tick $\theta$: up if $m_{\tau+\Delta\tau}-m_\tau\ge\theta$, down if $\le-\theta$, otherwise stable, for $\Delta\tau\in\{10,50,100\}$ book updates. Forecast usability is

$$p_T=\frac{CT}{PT+TT-CT}$$

with $PT$ potential, $TT$ executed and $CT$ correctly executed transactions (eq. 3).

**Methodology.** DeepLOB is trained separately for each stock, year and horizon (135 experiments) with a five-day rolling z-score. Stocks are grouped by mean spread relative to tick size.

**Dataset.** LOBSTER data for 15 NASDAQ stocks, 2017-2019, ten levels. Per year: 45 training days, 5 validation days drawn at random **from within the training period**, and 10 test days.

**Evaluation findings.** Average MCC without a probability threshold:

| Horizon (updates) | Small-tick | Medium-tick | Large-tick |
|---|---|---|---|
| 10 | 0.11 | 0.13 | 0.29 |
| 50 | 0.04 | 0.085 | 0.36 |
| 100 | 0.01 | 0.036 | 0.26 |

Raising the probability threshold raises MCC but lowers $p_T$. The authors conclude that high forecasting scores do not necessarily give actionable signals.

**Limitations.** One architecture and one exchange; the authors call for cross-exchange validation. Horizons in updates map to very different clock times across stocks. The code supports trading simulations, but the paper deliberately reports **no** simulation results.

**Relevance to MarketShift.** Motivates reporting by market regime and by asset, and evaluating decisions separately from forecast loss. Its threshold result is a caution for selective prediction: filtering by confidence can improve a score while breaking the sequence of decisions.

**Our implementation differs:** fixed clock-time horizons, a cost-regression target, a strictly chronological validation split, and decision value measured by simulated execution cost instead of $p_T$. No LOBFrame code is used.

---

### 7. LOBRE: Transferable Limit Order Book Representations for Low-Data Regimes

Linna, Baltakys, Kanniainen. arXiv:2612.30442v1, 18 December 2026. The PDF header reads "Published as a conference paper at ICLR 2027". <https://arxiv.org/abs/2612.30442>

**Access:** Existence verified on arXiv. Main text and Appendices A.1-A.6 read in full; the later appendices were read only in part.

**Research problem.** Can self-supervised pretraining on raw messages give a frozen encoder that is reusable across tasks and assets when labels are scarce, and which objective makes that work?

**Data level.** **Level 3**: Nasdaq messages in LOBSTER format (submission, partial cancellation, deletion, visible execution, hidden execution), one token per message. Ten-level snapshots are used in preprocessing but are *not* model inputs.

**Dataset.** 12 stocks, 94 trading days (2025-10-01 to 2026-02-13), about 2.0 billion messages. Six stocks are used for pretraining and six are held out. Six further "far" stocks from other sectors are tested in August 2026. The split is chronological: 75 / 9 / 10 days.

**Model.** Four-layer bidirectional transformer, width 256, four heads, windows of 512 messages, vocabulary of 667 tokens plus continuous price and volume, and rotary embeddings on cumulative scaled time. A learned attention pooler gives $z=\sum_i\alpha_i h_i$. The base has 2.35M parameters and each task head 0.13M.

**Masking scheme (MMM).** Each message position is selected independently with probability **0.20**. Of the selected positions about **81% are masked, 10% replaced by a random message and 9% left unchanged**. The same decision applies to all components of a message. Masking sets the token to MASK and the continuous features to 0.5. Loss is computed at selected positions only:

$$L_{MMM}=\tfrac14\,(L_c+15L_v+45L_p+25L_t)$$

with cross-entropy for the token and MSE for volume, price and inter-arrival time. This is **independent per-position masking, not block masking**.

**Aggregate Activity Forecasting (AAF).** From the pooled vector $z$, predict eight quantities at each offset $o\in\{25,50,100\}$ messages **after** the window ($L=512$):

1. Four signed net volumes: bid and ask, each for the best two levels and for levels 3-10. Each is new limit volume minus cancellations, deletions and executions, divided by the window's mean ten-level visible depth, times $L/o$.
2. Two price changes: best ask and best bid, divided by the window's mean spread.
3. Elapsed time to the offset, divided by the window duration, times $L/o$.
4. Number of visible executions, times $L/o$.

Targets are compressed and the loss is Smooth L1 on valid targets:

$$q(y)=\operatorname{sign}(y)\,(1-e^{-|y|/2}),\qquad L_{AAF}=\lambda_f\,\mathrm{SmoothL1}(\hat Y,Y),\ \lambda_f=100,\qquad L_{pre}=L_{MMM}+L_{AAF}$$

**Methodology.** Four short-horizon classification tasks (next mid-price move, spread crossing, order-flow imbalance, message frequency) scored by Macro-F1. Label budgets are the most recent $B$ days before validation, so they are nested; the main comparisons use $B\in\{1,15\}$. Baselines are gradient-boosted trees and logistic regression on 28 hand-crafted features, tuned DeepLOB and TABL, and the same transformer from scratch.

**Evaluation findings.**

| Main assets, mean Macro-F1 | Score |
|---|---|
| DeepLOB / TABL (tuned) | 0.390 / 0.387 |
| MMM-only, frozen | 0.390 |
| Transformer from scratch (tuned) | 0.395 |
| MMM-only, frozen, readout retrained | 0.409 |
| Gradient-boosted trees / logistic regression | 0.438 / 0.442 |
| MMM+AAF, frozen (primary) | 0.446 |
| MMM+AAF, fine-tuned | 0.452 |
| **AAF-only, frozen** (single run) | **0.463** |

- **Low data:** the frozen encoder's gain over scratch falls from +0.073 at one day to +0.028 at fifteen days on the main assets, and from +0.069 to +0.027 on held-out assets.
- **Masking alone does not help** a frozen encoder: MMM-only is level with scratch (-0.005, CI [-0.012, 0.002]). Adding AAF gives +0.055, of which 0.039 remains after both readouts are retrained.
- **No measurable benefit from adding masking to AAF:** AAF-only beats the combined objective by 0.017.
- **Against feature models:** the frozen encoder only matches trees and logistic regression on held-out assets. On the far assets it is below logistic regression (-0.018, CI [-0.032, -0.0003]).

**Limitations (stated by the authors).** Twelve large-cap stocks, one exchange feed, ten-day test periods. All tasks are related to order flow. Pretraining-seed variance is unmeasured. AAF-only is a single run and was not tested on held-out assets. AAF targets and task labels come from the same future order flow. There is no comparison with snapshot-level pretraining (SimLOB, LOBench).

**Relevance to MarketShift.** Basis for our two pretraining objectives and their ablation. It implies: (a) put a loss on the pooled vector the heads use; (b) retrain the readout before judging a masked-only encoder; (c) always run activity-only; (d) treat trees on engineered features as the bar; (e) tune baselines as carefully as the proposed model (their untuned DeepLOB runs collapsed to one class in 19 of 48 cases, against 4 of 48 after tuning).

**Our implementation differs:** **this is an adaptation of the ideas to Level 2, not a reproduction.**
- One token is a fixed-interval feature vector from Level-2 snapshots or updates, not one message. We have no order IDs and cannot separate cancellations from executions in size changes.
- Our masking may use blocks or feature groups (spec section 15), which differs from LOBRE's independent positions.
- Activity targets are clock-time aggregates (order flow, trades, spread, depth, realised volatility), not 25/50/100-message offsets, and signed net volume is only approximated from size changes.
- The downstream task is quantile regression of liquidity cost, on far less data and with smaller models.
- LOBRE's transfer results therefore cannot be assumed to carry over.

---

## C. Uncertainty

### 8. Conformalized Quantile Regression (CQR)

Romano, Patterson, Candès. *NeurIPS* 32, 2019. <https://arxiv.org/abs/1905.03222>

**Access:** Full text and Appendix A (arXiv v1). Equation numbers refer to that version.

**Research problem.** Prediction intervals with finite-sample coverage that also adapt to heteroscedasticity.

**Mathematical foundations (exact).** Quantile models are fitted with the pinball loss: $\rho_\alpha(y,\hat y)=\alpha(y-\hat y)$ if $y-\hat y>0$, else $(1-\alpha)(\hat y-y)$. Split the data into a proper training set $I_1$ and calibration set $I_2$, and fit $\hat q_{\alpha_{lo}},\hat q_{\alpha_{hi}}$ on $I_1$, with e.g. $\alpha_{lo}=\alpha/2$, $\alpha_{hi}=1-\alpha/2$.

Conformity score, eq. (9), for $i\in I_2$:

$$E_i=\max\{\hat q_{\alpha_{lo}}(X_i)-Y_i,\;Y_i-\hat q_{\alpha_{hi}}(X_i)\}$$

Finite-sample quantile, eq. (11):

$$Q_{1-\alpha}(E,I_2)=(1-\alpha)\Big(1+\frac1{|I_2|}\Big)\text{-th empirical quantile of }\{E_i:i\in I_2\}$$

With $n=|I_2|$ and the paper's definition $\hat Q_n(p)=Z_{(\lceil pn\rceil)}$ (Appendix A), this is an order statistic:

$$Q_{1-\alpha}(E,I_2)=E_{(k)},\qquad k=\lceil(1-\alpha)(n+1)\rceil$$

Interval, eq. (10):

$$C(x)=[\hat q_{\alpha_{lo}}(x)-Q_{1-\alpha}(E,I_2),\ \hat q_{\alpha_{hi}}(x)+Q_{1-\alpha}(E,I_2)]$$

**Guarantee (Theorem 1).** If the data are exchangeable, $P\{Y_{n+1}\in C(X_{n+1})\}\ge1-\alpha$. If the scores are almost surely distinct, coverage is also at most $1-\alpha+1/(|I_2|+1)$.

**Implementation notes.**
- Scores are **signed**. A negative $Q$ correctly *narrows* over-wide intervals. Clipping $Q$ at zero is a conservative modification and must be documented as one.
- If $k>n$ the interval must be infinite (our reading: the formula then asks for a quantile level above 1).
- Theorem 2 calibrates the two tails separately. As printed in arXiv v1 it uses the "$(1-\alpha_{lo})$-th empirical quantile" without the $(1+1/|I_2|)$ factor, while its proof invokes Lemma 2, which needs that factor. Use $\lceil(1-\alpha_{lo})(n+1)\rceil$ and $\lceil(1-\alpha_{hi}')(n+1)\rceil$ with tail miscoverages summing to $\alpha$ (our reading).

**Dataset and models.** Eleven regression benchmarks, 20 random splits, $\alpha=0.1$; quantile forests and quantile neural networks, against split conformal and locally adaptive variants.

**Evaluation findings.** Average length / coverage: CQR neural net 1.40 / 90.05%; CQR forest 1.41 / 90.33%; unconformalised quantile net 1.49 / 88.51%; locally adaptive neural net 1.81 / 89.95%. Separate-tail calibration lengthened the CQR net from 1.40 to 1.58.

**Limitations.** Coverage is marginal, not conditional, and needs exchangeability. The experiments use random splits, not time series.

**Relevance to MarketShift.** The static calibration baseline and the score used by the adaptive methods.

**Our implementation differs:** calibration data are a separate **chronological** block, not a random split. Overlapping 30 s labels are serially dependent, so exchangeability fails and Theorem 1 is **not** claimed; empirical coverage is reported instead.

---

### 9. Adaptive Conformal Inference Under Distribution Shift (ACI)

Gibbs, Candès. *NeurIPS* 34, 1660-1672, 2021. <https://arxiv.org/abs/2106.00170>

**Access:** Full main text (arXiv v3). Appendix proofs were not read.

**Research problem.** Keeping coverage online when the data distribution changes in unknown ways.

**Mathematical foundations (exact).** With score $S_t$ and score quantile function $\hat Q_t$, let $\hat C_t(\alpha_t)=\{y:S_t(X_t,y)\le\hat Q_t(1-\alpha_t)\}$ and $\mathrm{err}_t=\mathbb 1\{Y_t\notin\hat C_t(\alpha_t)\}$. The update, eq. (2), is

$$\boxed{\alpha_{t+1}=\alpha_t+\gamma\,(\alpha-\mathrm{err}_t)}$$

where $\alpha$ is the **target miscoverage** and $\alpha_1=\alpha$ in their experiments. A miss lowers $\alpha_t$ and widens the next interval. A variant, eq. (3), replaces $\mathrm{err}_t$ by $\sum_{s\le t}w_s\mathrm{err}_s$ with increasing weights summing to 1, and gave almost identical results.

Here $\hat Q(p)$ is the plain empirical quantile, eq. (1), *without* CQR's $(1+1/n)$ factor.

**Guarantee.** Assuming $\hat Q_t(x)=-\infty$ for $x<0$ and $+\infty$ for $x>1$: $\alpha_t\in[-\gamma,1+\gamma]$ (Lemma 4.1), and for any data sequence (Proposition 4.1)

$$\Big|\frac1T\sum_{t=1}^{T}\mathrm{err}_t-\alpha\Big|\le\frac{\max\{\alpha_1,1-\alpha_1\}+\gamma}{T\gamma}.$$

**Do not clip $\alpha_t$ to $[0,1]$ or cap infinite intervals** if this bound is to be cited: both break its assumptions.

**Dataset and models.** Daily stock volatility with GARCH(1,1) and a rolling 1,250-day score window; county-level 2020 US election votes with CQR. $\gamma=0.005$, $\alpha=0.1$.

**Evaluation findings.** Local coverage stays close to 90% and within the variation of an i.i.d. Bernoulli sequence, while fixed $\alpha$ drifts far from target. Normalising the score by predicted volatility matters: the unnormalised score gives much wider coverage swings.

**Limitations.** $\gamma$ must be chosen. The guarantee is a long-run average that says nothing about any one time or regime. **The authors state that the methods "are specific to cases where $Y_t$ is revealed at each time point" and list delayed responses as an open problem.** Delayed feedback is therefore our extension, not part of this paper.

**Relevance to MarketShift.** Core online calibrator.

**Our implementation differs:** labels mature 30 s after the prediction, so updates run from a pending queue. See "Delayed feedback" below.

---

### 10. Conformal Inference for Online Prediction with Arbitrary Distribution Shifts (DtACI)

Gibbs, Candès. *JMLR* 25(162), 1-36, 2024. <https://www.jmlr.org/papers/v25/22-1218.html>

**Access:** Full main text (JMLR PDF). Appendix proofs were not read.

**Research problem.** Removing ACI's need to know the step size, while controlling coverage over every local time window.

**Mathematical foundations (exact).** Let $\beta_t=\sup\{\beta:Y_t\in\hat C_t(\beta)\}$ and

$$\ell(\beta_t,\theta)=\alpha(\beta_t-\theta)-\min\{0,\beta_t-\theta\}.$$

ACI is (sub)gradient descent on this loss: $\alpha_{t+1}=\alpha_t-\gamma\nabla_\theta\ell(\beta_t,\alpha_t)$. DtACI runs $k$ ACI experts with different $\gamma_i$ and reweights them.

**Algorithm 1 (DtACI).** Inputs: $\{\gamma_i\}_{i=1}^k$, starting points $\{\alpha_1^i\}$, $\sigma$, $\eta$. Set $w_1^i=1$. For $t=1,\dots,T$:

1. $p_t^i=w_t^i/\sum_j w_t^j$
2. Output $\alpha_t=\alpha_t^i$ with probability $p_t^i$
3. $\bar w_t^i=w_t^i\exp(-\eta\,\ell(\beta_t,\alpha_t^i))$
4. $\bar W_t=\sum_i\bar w_t^i$
5. $w_{t+1}^i=(1-\sigma)\bar w_t^i+\bar W_t\,\sigma/k$
6. $\mathrm{err}_t^i=\mathbb 1\{Y_t\notin\hat C_t(\alpha_t^i)\}$ and $\mathrm{err}_t=\mathbb 1\{Y_t\notin\hat C_t(\alpha_t)\}$
7. $\alpha_{t+1}^i=\alpha_t^i+\gamma_i(\alpha-\mathrm{err}_t^i)$

**Algorithm 2 (deterministic; used for the paper's reported results).** Identical except that step 2 outputs $\bar\alpha_t=\sum_i p_t^i\alpha_t^i$, and $\mathrm{err}_t$ uses $\bar\alpha_t$. **We implement this one.**

Each expert is updated with **its own** error $\mathrm{err}_t^i$, not the error of the combined output.

**Hyperparameters used in the paper.**
- $\gamma\in\{0.001,0.002,0.004,0.008,0.016,0.032,0.064,0.128\}$, so $k=8$.
- Window $|I|=500$, and $\sigma=1/(2|I|)=1/1000$.
- $\displaystyle\eta=\sqrt{\frac{3}{500}}\sqrt{\frac{\log(2k\cdot500)+1}{(1-\alpha)^2\alpha^2}}$, which is about 2.72 for $k=8$, $\alpha=0.1$ (our arithmetic).
- Online alternative: $\eta_t=\sqrt{(\log(2k\cdot500)+1)/\sum_{s=t-501}^{t}E[\ell(\beta_s,\alpha_s)^2]}$. The authors report nearly identical results.

**Computing $\beta_t$ (our derivation).** With $n$ stored scores and the plain empirical quantile, $\beta_t=1-\frac1n\#\{i:S_i<S_t\}$. It is 1 when no stored score is smaller and 0 when all are.

**Guarantees.** Theorem 4 bounds the average pinball regret on any interval in terms of the drift of the optimal $\alpha_t^*$. Exact long-run coverage (Theorem 6) requires $\eta_t,\sigma_t\to0$. **With the constant values above, long-run coverage can be slightly biased**; the authors found the bias too small to matter in their examples.

**Dataset and evaluation findings.** Simulations, daily stock volatility and county COVID-19 case counts. DtACI adapts better than AgACI and MVP after abrupt shifts and is slightly worse when the data are stationary. Its local coverage on stocks matches an i.i.d. Bernoulli sequence closely.

**Limitations.** More hyperparameters ($\sigma$, $\eta$, the $\gamma$ grid). The COVID example forecasts a week ahead, but the main text does not discuss delayed labels and the algorithm assumes $\beta_t$ is known before step $t+1$.

**Relevance to MarketShift.** The adaptive calibrator that avoids hand-picking $\gamma$.

**Our implementation differs:** weights and experts are updated only when labels mature, in maturity order. The paper's regret bound was not derived for that case and is not claimed.

---

### Delayed feedback: what is and is not supported

**Supplementary source.** Dixit et al., "Adaptive Conformal Prediction for Motion Planning among Dynamic Agents", L4DC 2023, PMLR 211, 300-314. <https://arxiv.org/abs/2212.00278>. **Access:** only the part of Section 3 that defines the delayed update and its coverage theorem. It was added because the three papers above do not cover delay.

Dixit et al. handle $\tau$-step-ahead predictions with a time-lagged score $R_t^\tau=\lVert Y_t-\hat y_{t-\tau}^\tau\rVert$, updating (their notation: $\delta$ is target miscoverage)

$$\delta_{t+1}^\tau=\delta_t^\tau+\gamma(\delta-e_t^\tau),\qquad e_t^\tau=\mathbb 1\{R_t^\tau>C_t^\tau\}.$$

The lagged error is compared with the **current** region $C_t^\tau$, not the region issued when the prediction was made. Their coverage theorem is stated only for one-step-ahead errors.

There are thus two designs, and the code should say which one it uses:

| | Error evaluated against | What long-run coverage refers to |
|---|---|---|
| A (Dixit et al.) | the region in force when the label matures | that later region, not the interval issued |
| B (issued interval) | the interval stored with the prediction | the intervals actually issued |

**Recommendation: B**, because it measures the coverage a user experienced.

**Bound for B (our derivation, not from any cited paper).** Let the update between steps $s$ and $s+1$ use $\mathrm{err}_{s-D}$ from the stored interval. Under the ACI convention of infinite and empty intervals outside $[0,1]$, once $\alpha_s$ crosses 0 or 1 at most $D$ further updates can push it the wrong way. Hence $\alpha_s\in[-(D+1)\gamma,\,1+(D+1)\gamma]$, and over $T$ matured labels

$$\Big|\frac1T\sum\mathrm{err}-\alpha\Big|\le\frac{\max\{\alpha_1,1-\alpha_1\}+(D+1)\gamma}{T\gamma}.$$

$D=0$ recovers Proposition 4.1. With a 30 s horizon and a 5 s stride, $D=5$ if a label is usable at the decision made exactly 30 s later, otherwise $D=6$. A throwaway simulation of 3,000 random and adversarial miss sequences ($D\le7$) found no violation of either bound. That is a check, not a proof, so add a unit test in the repository before quoting it elsewhere.

The score window must also contain **matured** scores only.

---

## D. Simulation

### 11. JAX-LOB: A GPU-Accelerated Limit Order Book Simulator

Frey, Li, Nagy, Sapora, Lu, Zohren, Foerster, Calinescu. *ICAIF '23*, 583-591. <https://arxiv.org/abs/2308.13289>

**Access:** Full text (arXiv v1).

**Research problem.** Simulating many order books in parallel for reinforcement learning.

**Mathematical foundations.** Each side is a fixed array of $N$ orders $(P,Q,OID,TID,T_s,T_{ns})$. Matching an incoming order $a$ with a standing order $s$ gives $Q_s'=\max(0,Q_s-Q_a)$ and $Q_a'=Q_a-Q_s$, repeated in price-time priority. The execution reward is $\sum_jQ_j(P_j-P_{VWAP})+\lambda\sum_jQ_j(P_{VWAP}-P_{init})$, summing over the agent's trades.

**Methodology and algorithm.** Unsorted fixed-size arrays suit JIT compilation. Messages within a book are strictly serial, so parallelism comes from running many books with `vmap`. A recurrent PPO agent executes an order over 30-minute episodes, with any remainder sent as a market order one minute before the end.

**Dataset.** LOBSTER message data: TSLA (2 January 2015) for roll-out timing and AMZN (April 2021) for training. The execution example uses a single day of data.

**Evaluation findings.** The authors report at least a 5x speed-up over their comparable CPU environment and about 7x for the RL training loop (550 against 74 steps per second). CPU roll-out timings were taken on an Apple M1 and the GPU ones on an Nvidia 2080 Ti.

**Limitations.** Replayed messages do not react to the agent, so only direct impact is captured. The RL result is preliminary, with no out-of-sample test. The initial book is built from ten-level **Level-2** data by assuming **exactly one order per price level**, since queue composition is unknown.

**Relevance to MarketShift.** Sets out what historical replay can and cannot show, and gives a precedent for forced completion of the parent order. Its initialisation workaround shows that Level 2 does not determine queue position.

**Our implementation differs:** a deterministic C++20 CPU replay of aggregated Level-2 price levels, with no individual orders, queue position or passive fills inferred from queues. Schedules take visible liquidity, there is no RL agent, and unfilled quantity is accounted for explicitly. Timings are not comparable with this paper's.

---

## E. Volatility

### 12. A Simple Approximate Long-Memory Model of Realized Volatility (HAR-RV)

Corsi. *Journal of Financial Econometrics* 7(2), 174-196, 2009 (online November 2008). <https://doi.org/10.1093/jjfinec/nbp001>

**Access:** Abstract only; the article is paywalled. A third-party PDF of the journal version exists but its authorisation could not be confirmed, so it was not used. Equations come from an open accepted manuscript co-authored by Corsi: Corsi, Audrino, Renò, "HAR Modeling for Realized Volatility Forecasting" (2012), <https://openaccess.city.ac.uk/id/eprint/4438/> (`corsi2012har`, read in part).

**Research problem.** Reproducing the long memory of volatility with a simple model.

**Mathematical foundations (from the 2012 chapter, not the 2009 article).** With $\log\hat V_t^{(n)}=\frac1n\sum_{j=1}^{n}\log\hat V_{t-j+1}$, the usual three-component form is

$$\log\hat V_{t+1}^{(1)}=c+\beta^{(1)}\log\hat V_t^{(1)}+\beta^{(5)}\log\hat V_t^{(5)}+\beta^{(22)}\log\hat V_t^{(22)}+\varepsilon_{t+1}$$

for daily, weekly (5) and monthly (22) components, estimated by OLS. The chapter notes that the original paper is specified in terms of $\hat V_t$ rather than its logarithm.

**Methodology and model.** An additive cascade of volatility components over different horizons, giving a restricted autoregression.

**Dataset.** Not stated in the abstract. The chapter uses S&P 500 data.

**Evaluation findings (2009 abstract).** Although it is not a true long-memory model, HAR-RV reproduces long memory, fat tails and self-similarity in simulations, and shows "remarkably good forecasting performance". No numbers were accessible.

**Limitations.** Not assessable from the abstract. The chapter notes that residuals often show volatility clustering and that jumps and leverage effects add predictive power.

**Relevance to MarketShift.** Benchmark for the secondary volatility task, and a template for multi-horizon averages as cheap features.

**Our implementation differs:** horizons must be redefined for intraday, 24/7 crypto data (for example seconds to minutes), so this is a **HAR-style** regression, not Corsi's daily/weekly/monthly model. A small constant is needed before taking logs when realised variance is zero.

---

## F. Benchmark data

### 13. Benchmark Dataset for Mid-Price Forecasting of LOB Data (FI-2010)

Ntakaris, Magris, Kanniainen, Gabbouj, Iosifidis. *Journal of Forecasting* 37(8), 852-866, 2018. <https://arxiv.org/abs/1705.03233>

**Access:** Full text (arXiv v5). The dataset itself was not downloaded.

**Research problem.** Providing a public benchmark for mid-price prediction from order books.

**Mathematical foundations.** The label is the relative change of the mean of the next $k$ mid-prices against the current one, $\big(\frac1k\sum_{j=i+1}^{i+k}m_j-m_i\big)/m_i$, with a threshold of 0.002 for up / stationary / down. The ridge baseline solves $W^*=\arg\min\lVert W^TX-T\rVert_F^2+\lambda\lVert W\rVert_F^2$, so $W=(XX^T+\lambda I)^{-1}XT^T$.

**Dataset.** Five Helsinki stocks, ten trading days (1-14 June 2010), about 4 million events reduced to 394,337 samples (one per ten events), 144 features. Only **normalised** versions are released (z-score, min-max, decimal precision), specifically to prevent reconstruction of the original prices.

**Methodology.** Anchored day-by-day cross-validation: train on days $1..i$, test on day $i+1$, nine folds. Horizons are the next 1, 2, 3, 5 and 10 representations.

**Models.** Ridge regression and a single-hidden-layer RBF network.

**Evaluation findings.** The authors summarise performance as about 46% F1. With z-score data at the fifth-event horizon, ridge reaches 0.427 and the network 0.459.

**Limitations.** Short, old and from a less liquid market. The features lack order-flow sequence information. Briola et al. criticise the dataset for its fixed preprocessing and risk of overfitting.

**Relevance to MarketShift.** Usable only for an optional direction-classification sanity check.

**Our implementation differs:** **FI-2010 cannot support our primary task.** Its prices are normalised to prevent reconstruction, so a basis-point liquidity cost cannot be computed from it. Any FI-2010 experiment must be reported separately from the liquidity-cost results.

**Licence:** not verified. The dataset landing page blocked automated access. Check its terms in a browser before downloading or redistributing.

---

## Synthesis for MarketShift

Design implications, not results:

1. **Baselines first.** Seasonal averages and AR(1) beat LSTM and GRU in paper 1, and engineered-feature models beat every tuned end-to-end deep model in paper 7. Persistence, seasonal and tree baselines need equal tuning effort.
2. **Forecast loss is not decision value.** Papers 1 and 6 both show rankings changing when the evaluation moves from forecast error to decisions.
3. **Pretraining objective matters more than pretraining itself.** Paper 7 predicts that masked-only pretraining may not help a frozen encoder. The four-way ablation is essential and a null result is plausible.
4. **Guarantees.** CQR's needs exchangeability, which our data lack. ACI's is a long-run average and assumes immediate labels. Report empirical coverage overall, over rolling windows and by regime.
5. **Level-2 limits.** Order identity, queue position and cancellation-versus-execution are unobservable. Paper 11 had to assume one order per level.

### Gaps to close by hand

- Read Athena (listed as open access) and the published version of paper 1 in a browser.
- Obtain Amaya et al. (2018) and Corsi (2009) through a library.
- Confirm the FI-2010 dataset licence.
