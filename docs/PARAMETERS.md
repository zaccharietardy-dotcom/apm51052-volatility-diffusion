# Where every number comes from

**Paper**: Han et al., arXiv:2609.13402v4. **Code**: their repository at revision 479a920.
**VolGAN**: Vuletić's public repository. **Data**: computed from public S&P 500 and VIX series.
**Ours**: a choice of this project, with its reason.

## Surface and history

| Value | Meaning | Source |
| --- | --- | --- |
| 11 moneyness x 9 maturities = 99 points | surface grid | Paper p. 9 |
| 22 days: 21 observed, 1 generated | window | Paper p. 9 |
| stride of one day | overlapping windows | Paper p. 9 |
| bandwidths 0.01 and 0.01, vega weights | smoothing of quotes | Paper p. 9 (method), Code `shared_grid_preprocessing.py` (values) |
| 4,600 training and 1,200 test days | lengths | Ours, rounded from 4,642 and 1,173 sessions on the paper's dates |

## Diffusion

| Value | Meaning | Source |
| --- | --- | --- |
| 200 noise steps, cosine schedule | noising and sampling | Paper p. 9 |
| offset 10 in the cosine | shape of the schedule | Code `cosine_beta_schedule` |
| width 256, 8 layers, 4 heads, feed-forward x2, dropout 0.1 | Transformer | Code `config.py` |
| predict the clean state, weight a²/b² | objective | Code (`pred_x0`, SNR weight) |
| 1,000 epochs, batch 256, rate 7e-5, weight decay 0.01 | training | Paper p. 9 |
| warm-up on 1600/3000 of epochs, final rate 1e-6, betas (0.9, 0.99), clipping at 1 | optimiser | Code |
| 32-bit arithmetic | precision | Ours: the code uses 16-bit mixed precision on CUDA |
| seeds 20260623, then +100,000 per repetition | training randomness | first one from Code README, others ours |

## Fine-tuning

| Value | Meaning | Source |
| --- | --- | --- |
| rank 8, KL weight 0.1, batch 32, rate 1e-4 | LoRA | Paper p. 9 |
| 200 updates | length | Code README (`--steps 200`). The paper says 200 epochs |
| scale 16/8 = 2, clipping at 1 | LoRA scale | Code |
| penalty on standardised coordinates | reward | Code: `iv_bs` receives network outputs directly |

## VolGAN

| Value | Meaning | Source |
| --- | --- | --- |
| 32 noise inputs, layers 16 and 32, 16 in the discriminator | networks | VolGAN example |
| 25 then 10,000 epochs, batch 100, RMSprop at 1e-4 | training | VolGAN example |
| slopes measured on log-IV during the 25 first epochs too | penalty scale | Ours: the public code uses IV there and log-IV afterwards |
| 1,000 scenarios | hedging | Paper p. 11 |

## Hedging

| Value | Meaning | Source |
| --- | --- | --- |
| strikes 0.75, 0.8, 0.9, 1.1, 1.2, 1.25 | targets | Paper p. 11 |
| puts 0.9, 0.95, 0.975, calls 1, 1.025, 1.05, 1.1, spot | instruments | Paper p. 11 |
| 100 scenarios | diffusion | Paper p. 11 |
| 100 validation scenarios | choice of alpha | Code README |
| alpha from 0.01 to 0.20 by 0.01, AIC | penalty | Paper p. 11 (AIC), Code (grid) |
| 21 sessions, 56 episodes | one month, monthly starts July 2018 - February 2023 | Code (expiry nearest to 30 days) |
| hedge ratio frozen above 10 | delta-vega | Code `PHI_VEGA_CAP` |
| episodes 21-25 | crisis panel | Ours, after the paper's window of 13 February - 21 July 2020 |
| cumulative error plus fees | Tables 1 and 2 | Code. The text of the paper defines a one-day error |
| index at 3,000 | unit | Ours: only fixes the scale of the errors |
| half-spread 0.05 + 0.5% of the price | cost | Ours: the paper uses real spreads, which are not public |

## Synthetic market

| Value | Meaning | Source |
| --- | --- | --- |
| kappa 5.94, theta 0.026, xi 0.39, rho -0.935, lam 2.65, mu_j -0.016, sigma_j 0.0267, mu_v 0.269 | dynamics | Data, random search on the statistics of `results/calibration.csv` |
| 0.3 crises per year | frequency | Data: 7 in 23 years |
| -9.47% and VIX 80.86, -12.77% and VIX 82.69 | the two pinned crises | Data: 2008 and 2020 |
| 50 quotes per day, error 0.02 | noise | fitted to Figure 3 and daily VIX moves |
| mu_c -0.05, sigma_c 0.03 | index jump in a crisis | Ours, not fitted |
| zero rates, dividends and risk premium | simplification | Ours. It gives a known truth for the extension |

## Extension

| Value | Meaning | Source |
| --- | --- | --- |
| eta 0.05, floor 0.01 point | tolerance of the reweighting | Ours. The floor avoids dividing by a zero move |
