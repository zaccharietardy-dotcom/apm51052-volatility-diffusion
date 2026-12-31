# Study on real options

The authors' code, revision 479a920, on SPX quotes. Their OptionMetrics data are licensed, so we use
[optionsDX](https://www.optionsdx.com/), which gives end-of-day files after a free registration.

1. Download SPX, end of day, 2010 to 2023 (first quarter is enough for 2023). Keep the names
   `spx_eod_*.7z` and put the archives in one folder. Do not commit them.
2. Run, from the root of the repository:

```sh
real/run.sh setup              # authors' code, its environment, its tests, equivalence of the two codes
real/run.sh data <folder>      # quotes in the authors' format, surfaces, training windows
real/run.sh train 0            # one repetition, about 2 hours on an M4 Max. Then 1 and 2
real/run.sh compare            # results/real: tables, intervals, figure
```

| File | Role |
|---|---|
| `convert.py` | cleans quotes, recomputes implied volatilities, writes the authors' layout |
| `pretrain.py` | their training script with its outputs in `work/` |
| `finetune_real.py`, `equivalence.py` | our faster fine-tuning loop, and the check that it matches theirs |
| `volgan_real.py` | our VolGAN on the same surfaces |
| `backtest.py` | their backtest, with scenarios shared by the six strikes |
| `compare_real.py` | reading rules of [the protocol](../docs/PROTOCOL_REAL.md) |
