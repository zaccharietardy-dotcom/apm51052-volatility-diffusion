# Synthetic replication protocol

Written on 30 December 2026, before any model of this second study was trained.

## Why a second study

The first one is kept in `results/v1-announced-stress` (code at commit 8033af9). Its results were
read before this protocol was written. Four choices made it an unfair test of the paper:

- The stress period was a known schedule. Option prices rose months ahead, producing surfaces
  absent from training. Just before the stress, 90% scenario intervals for the one-month
  volatility held the realised value on 8% of days, against 86% on a fresh calm path.
- Training contained no crisis, while the paper's sample contains 2008.
- Smoothed training surfaces had no static arbitrage, so fine-tuning had nothing to remove.
- The main table showed one-day errors. The authors' code (`summarize_hedging_results.py`,
  `backtest_diffusion.py`) tabulates the error accumulated since the start of the episode.

The networks, their settings and the hedging rules do not change. The market was set from market
statistics alone, before any training or hedge (`make calibrate`, output in
`results/calibration.csv`). Targets are computed from public series on the paper's dates: S&P 500
closes (Yahoo Finance) and the VIX (FRED, series VIXCLS). Frequencies of static arbitrage are
measured on the bitmap of Figure 3. These series set the simulator. No model sees them.

A first version of this market, tuned on remembered orders of magnitude, was discarded after
checking it against the real series. Its training was stopped before any result.

## Reading rules, fixed in advance

- Three training repetitions (`--seed 0, 1, 2`) on the same market. We report their mean and range,
  never the best one. Figures show repetition 0.
- Main measure: standard deviation and 1% VaR of the cumulative error, crisis episodes included and
  excluded, as in Table 1 of the paper. The other tail is read before any claim on tail risk.
- "A hedges better than B" requires a smaller value in the three repetitions and a 95% interval of
  the paired difference below zero, redrawing whole episodes. Otherwise: "not shown".
- "Fine-tuning removes arbitrage" requires each frequency above 1e-5 to fall in the three repetitions.
- This study is run once. Its results are reported whatever they are, next to those of the first.
  A later change would be a separate variant, labelled as such.

## Market and data

1. Simulate 4,600 training days (seed 20260623) and an independent 1,200-day test path (seed 552304)
   after a burn-in of 1,000 days. Bates dynamics plus rare crises that hit the index and its
   variance together (`market/bates.py`). Rates and dividends are zero and P = Q. OTM prices come from
   Fourier inversion with an exact characteristic function. Black-Scholes is inverted by bisection.
2. Crises arrive at random, 0.3 per year: the VIX closed above 40 after six months below it seven
   times in 23 years. One day of each path is set to an observed extreme. Training day 2190 gets
   the return of 15 October 2008 (-9.47%) and the VIX peak of that crisis (80.86). Test day 445
   gets 16 March 2020 (-12.77%, 82.69). Prices include the average frequency of crises, never a date.
3. Each day quotes 50 contracts at random moneyness and maturity, with Gaussian errors of standard
   deviation 0.02 on log-IV. Smooth them with the paper's vega-weighted Gaussian kernel (squared
   bandwidths 0.01). Models see this surface only. Calendar, call-spread and butterfly penalties
   exceed 1e-5 on 33%, 18% and 15% of training days, against 17%, 23% and 26% in the paper.
4. Traded contracts and Greeks use the true surface, scenarios start from the smoothed one. The
   authors' code also separates the OptionMetrics volatility surface from the smoothed quotes.
   The half-spread in points is 0.05 + 0.005 x price. Spot trades have no spread.
5. Use 56 non-overlapping 21-session episodes. The panel "without crisis" drops episodes 21-25,
   the crisis month and the four after it.

Known gaps with the real market: a single variance factor cannot both leave a crisis fast and
persist for months. The simulated VIX takes 71 sessions to fall from its peak to 40 (24 in reality)
and its 126-day autocorrelation is 0.12 (0.48). Jump sizes of the index in a crisis are set by hand.

## Generators

- **AD-Seq-Vol.** Each state stacks log-IV and the daily log return broadcast over the grid.
  Use 4,579 overlapping 22-day windows with stride one. Standardise each position and
  coordinate from training windows only. Randomly select the target day during training.
  Causal attention restricts it to the prefix. At test time 21 observed days condition the next.
  The Transformer has width 256, eight layers, four heads, feed-forward width 512 and dropout 0.1.
  Use the released x0 objective with SNR weights and cosine offset 10. Run 1,000 epochs of
  AdamW with batch size 256, weight decay 0.01, gradient clipping at one, 533 warm-up epochs
  to 0.00007 and cosine decay to 0.000001. We use single precision, the final weights and
  a 200-step DDPM. Cached history is checked against full forward passes.
- **AD-Seq-Vol-FT.** Begin with that same final checkpoint. Page 9 says 200 epochs.
  The authors’ [command](https://github.com/yinbinhan/volatility-surface-simulation/blob/479a920/README.md#L99-L116)
  runs 200 online updates. We follow the command with 32 fresh 22-day paths per update,
  LoRA rank 8, AdamW at 0.0001 and regularisation weight 0.1. Generated prefix states
  are detached between days. We accumulate the gradients of the 22 days before updating.
  Like the released `iv_bs` function, the training reward exponentiates standardised network
  coordinates directly. The implementation’s KL proxy sums coordinate-mean squared noise
  differences over transitions and examples. Evaluation inverts the scaling before calculating
  option prices and violations. The training reward may therefore disagree with financial
  penalties measured in true units.
- **VolGAN.** Independent implementation based on Vuletić and Cont and their public example.
  Condition on the latest log-IV surface, two annualised log returns and realised volatility
  over the preceding 21 returns. Generate the next annualised return and changes in log-IV.
  Use 32 latent inputs, hidden widths 16 and 32, a 16-unit discriminator and softplus
  activations. Use RMSprop at 0.0001 with batches of 100. Match adversarial and squared
  slope gradient norms for 25 epochs, then train for 10,000 epochs. Adapt both slope
  penalties to the physical axes of the 9 × 11 grid. We evaluate raw draws. Han et al.
  describe their own implementation but do not distribute its exact weights or recipe.

## Financial tests

Figure 2 rolls forward three days, each new observation entering the next history.
Figure 3 compares calendar, call-spread and butterfly violation frequencies using 100
draws per test day per model and the training observations. The same scenarios feed the
hedging test, with 900 additional VolGAN draws per day.

For strikes 0.75, 0.8, 0.9, 1.1, 1.2 and 1.25 times initial spot, hedge a long straddle
with spot, three puts and four calls, removing any target leg. Strikes stay fixed.
Bilinearly interpolate the IV surface and extrapolate from the nearest edge cell.
Compare no hedge, delta, delta–vega (freeze the last ratio if its magnitude exceeds 10),
VolGAN, AD-Seq-Vol and AD-Seq-Vol-FT. Choose the transaction penalty by AIC on day one
using separate training and validation scenarios (100 validation draws). Generate fresh
trading scenarios daily, 100 for each diffusion and 1,000 for VolGAN. Use coordinate
descent with an unpenalised intercept, checking optimality on the active set.

Tables 1–2 and Figures 4–6 use the authors’ script convention: cumulative ΔV − φ·ΔH plus fees.
Also save Eq. (12)’s daily residual ΔV − A − φ·ΔH.
VaR at p is the negative empirical p-quantile of signed errors. A positive shift can
improve this statistic while increasing the opposite tail. Read it alongside dispersion
and signed means. The 7,056 daily rows per strategy share days and contracts.

## Extension

Han et al., section 5, identify dynamic no-arbitrage as an open problem.
On identical base-model scenarios, tilt the weights towards zero mean changes of the
traded instruments with a soft entropy constraint (tolerance 0.05 after scaling).
Compare the mean absolute standardised drift, effective sample fraction and hedging errors.
This one-step diagnostic relies on the simulated zero risk premium and cannot certify
dynamic absence of arbitrage over a path.
