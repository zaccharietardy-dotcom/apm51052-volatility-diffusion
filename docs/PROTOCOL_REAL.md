# Real-data replication protocol

Written on 30 December 2026, after the synthetic study was read and before any network was trained on
real options. Only 2020 had been looked at, to check file quality.

## Question
Do we recover Table 1 of Han et al. when their own code is run on freely available SPX quotes?

## Data
- optionsDX, SPX, end of day, January 2010 to March 2023. The paper uses OptionMetrics from 2000.
- Training: first day to 16 June 2018. Test: monthly windows starting July 2018 to February 2023. Same dates as
  the paper, except that training starts ten years later and contains no 2008.
- `real/convert.py` rewrites the quotes in the layout of the authors' code. The OptionMetrics volatility
  surface, used to mark contracts, is rebuilt for each listed expiry from out-of-the-money quotes. A first version, on a
  delta grid, extrapolated badly: one straddle went from 346 to 1,451 and back in two days (December 2018). It was
  replaced after running delta and delta-vega hedges, before training any network.
- Implied volatility, delta and vega are recomputed from mid prices with the net carry given by put-call
  parity. The publisher's ignore the forward: on 17 May 2019 its call and put volatilities at the same strike
  were 32% and 0%. Days when the exchange was closed are removed.
- Corrected after reading the first results (31 December 2026). From 25 July to 3 October 2022 the publisher writes
  bid = ask (mostly 0.05) when the bid size is zero, that is, when nobody buys: 22,320 quotes, none in other weeks and
  none in the training years. The spread, hence the trading cost, was zero, and the hedge bought millions of worthless
  options in September 2022, with every model. These bids are set to 0. No network is retrained; the hedging tests are
  run again. First results are kept in `results/real/before-correction`.
- Normalisation statistics and training windows use training dates only.

## Code
Authors' repository, revision 479a920. Only change: the device (`cuda` becomes `mps`). Settings are those of
their README. VolGAN is absent from their repository: ours is plugged into their backtest.
The six strikes share the same draws on a given date, which divides sampling time by six.

Fine-tuning uses our loop, five times faster on this machine. On the same weights and draws, the two codes
agree: network output within 1.2e-7, reward and KL penalty to six digits, clipped gradient within 1.3e-6 for a
largest entry of 0.12 (checked before training).

## Reading rules
- Three training seeds: 20260623, 20360623, 20460623. Mean and range are reported, never the best.
- Main measure: SD and 1% VaR of the error as written by their scripts, pooled over the six strikes, with
  and without the COVID windows. The upper 1% tail is reported too.
- "A hedges better than B": smaller in the three repetitions and 95% interval of the mean gap below zero,
  redrawing whole monthly windows. Otherwise "not shown".
- "Fine-tuning removes arbitrage": each frequency above 1e-5 falls in the three repetitions.
- Run once. Reported whatever the outcome, beside the synthetic study.
