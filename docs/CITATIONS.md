# Sources

## Paper and code under study

- Y. Han, J. Y. Zhang, M. Torres, F. Acero and R. Xu (2026).
  [Diffusion models for dynamic volatility surface generation and data-driven hedging](https://arxiv.org/abs/2609.13402v4).
- [Reference code, revision 479a920](https://github.com/yinbinhan/volatility-surface-simulation/tree/479a920).
  We reimplemented the training, LoRA, preprocessing and hedging methods for synthetic data.
  See [protocol](PROTOCOL.md) for the numerical choices.
- [VolGAN research repository](https://github.com/milenavuletic/VolGAN) and
  [article](https://doi.org/10.1080/1350486X.2025.2471317). The network architecture,
  conditioning variables and optimisation settings informed our independent implementation.

## Methods
- D. Bates (1996). *Jumps and stochastic volatility: exchange rate processes implicit in
  Deutsche Mark options*. Review of Financial Studies 9(1), 69-107. Synthetic market.
- S. Heston (1993). *A closed-form solution for options with stochastic volatility*. Review of Financial Studies 6(2).
- B. Anderson (1982). *Reverse-time diffusion equation models*. Stochastic Processes and their Applications 12(3).
- P. Vincent (2011). *A connection between score matching and denoising autoencoders*. Neural Computation 23(7).
- J. Ho, A. Jain, P. Abbeel (2020). *Denoising diffusion probabilistic models*. NeurIPS.
- A. Nichol, P. Dhariwal (2021). *Improved denoising diffusion probabilistic models*. ICML. Cosine schedule.
- Y. Song et al. (2021). *Score-based generative modeling through stochastic differential equations*. ICLR.
- J. Song, C. Meng, S. Ermon (2021). *Denoising diffusion implicit models*. ICLR.
- T. Salimans, J. Ho (2022). *Progressive distillation for fast sampling of diffusion models*. ICLR. The v output.
- E. Hu et al. (2022). *LoRA: low-rank adaptation of large language models*. ICLR.
- R. Tibshirani (1996). *Regression shrinkage and selection via the lasso*. JRSS B 58(1).
- M. Avellaneda, R. Buff, C. Friedman, N. Grandechamp, L. Kruk, J. Newman (2001). *Weighted Monte Carlo: a new technique for calibrating asset-pricing models*.
  International Journal of Theoretical and Applied Finance 4(1), 91-119. Entropic weights on scenarios.
- R. Cont, M. Vuletić (2023). *Simulation of arbitrage-free implied volatility surfaces*. Applied Mathematical
  Finance 30(2), 94-121. Source of the static arbitrage penalty, cited through Han et al.
- M. Vuletić, R. Cont (2024). *VolGAN: a generative model for arbitrage-free implied volatility surfaces*.
  Applied Mathematical Finance 31(4), 203-238.
- R. Cont, M. Vuletić (2025). *Data-driven hedging with generative models*. Annals of Operations Research 366(1), 281-312
  (online 2025, volume of 2026), doi 10.1007/s10479-025-06867-3. Preprint: SSRN 5282525. The article itself
  was not accessible. It is cited through its description by Han et al.

- H. Cao, M. Chen, Y. Han, R. Xu (2026). *Diffusion models for adaptive sequential data generation*. arXiv:2606.06007.
- Y. Han, M. Razaviyayn, R. Xu (2025). *Stochastic control for fine-tuning diffusion models: optimality, regularity, and convergence*. ICML. arXiv:2412.18164.
- M. Davis, D. Hobson (2007). *The range of traded option prices*. Mathematical Finance 17(1), 1-14. Static arbitrage conditions.
- P. Carr, D. Madan (1999). *Option valuation using the fast Fourier transform*. Journal of Computational Finance 2(4), 61-73.
- M. Broadie, Ö. Kaya (2006). *Exact simulation of stochastic volatility and other affine jump diffusion processes*.
  Operations Research 54(2), 217-231.
- H. Akaike (1974). *A new look at the statistical model identification*. IEEE Transactions on Automatic Control 19(6), 716-723.
- D. Duffie, J. Pan, K. Singleton (2000). *Transform analysis and asset pricing for affine jump-diffusions*. Econometrica 68(6). Variance jumps.

## Data
- Real options: [optionsDX](https://www.optionsdx.com/), SPX, end of day, January 2010 to March 2023.
  Free account. The files are not redistributed here.
- S&P 500 closes: Yahoo Finance, ^GSPC. VIX: FRED, series VIXCLS. Used to fit the simulator
  and to drop days when the exchange was closed.

## Software
NumPy, SciPy, PyTorch, pandas, Matplotlib. Exact versions are in `uv.lock`.
The report layout uses the public `polytechnique` LaTeX package (LaTeX Project Public License).
