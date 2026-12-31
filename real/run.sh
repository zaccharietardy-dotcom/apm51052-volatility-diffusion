#!/bin/bash
# Real-data study. Usage: real/run.sh setup | data <folder of archives> | train <repetition> | compare
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/work" && cd "$HERE/work"
PY=$PWD/.venv/bin/python
export PYTHONPATH=$HERE:$HERE/../src:$PWD/code PYTORCH_ENABLE_MPS_FALLBACK=1
WINDOWS=data/win_train/shared_grid_30d

case $1 in
setup)
  git clone https://github.com/yinbinhan/volatility-surface-simulation code
  git -C code checkout -q 479a920
  touch code/scripts/__init__.py
  if [ "$(uname)" = Darwin ]; then
    sed -i '' "s/torch.cuda.is_available/torch.backends.mps.is_available/; s/['\"]cuda['\"] if/'mps' if/" \
      code/adapted_sequential_diffusion/{config,sequential_diffusion}.py code/scripts/diffusion/{fine_tune,sample_lora}.py
  fi
  uv venv --python 3.12 .venv && uv pip install --python "$PY" -r "$HERE/requirements.lock"
  (cd code && "$PY" -m pytest -q tests)
  "$PY" "$HERE/equivalence.py"
  ;;
data)
  "$PY" "$HERE/convert.py" "$2" data $(seq 2010 2023)
  "$PY" code/scripts/data/shared_grid_preprocessing.py --data-root data --output-dir data/surf_train --end-date 2018-06-16
  "$PY" code/scripts/data/shared_grid_preprocessing.py --data-root data --output-dir data/surf_test --start-date 2018-05-01
  "$PY" -m hedging.implied_rate --data-root data --start-year 2018 --end-year 2023 --out data/implied_rate.csv
  "$PY" code/scripts/data/prepare_shared_grid_data.py --processed-dir data/surf_train --output-dir data/win_train \
    --channel-mode iv --seq-len 22 --conditioning-length 21
  ;;
train)
  K=$2; OUT=runs/$K; mkdir -p "$OUT" "results/$K"
  "$PY" "$HERE/pretrain.py" "$OUT" --data_path "${WINDOWS}_logiv_return.npy" \
    --conditioning_path "${WINDOWS}_conditioning.npy" --conditioning_length 21 --window_length 22 \
    --epochs 1000 --seed $((20260623 + 100000 * K)) --gpu 0
  cp "$(find "$OUT/models" -name model-epoch-1000.pt)" "$OUT/base.pt"
  "$PY" "$HERE/volgan_real.py" "$K" "$OUT/volgan"
  "$PY" "$HERE/finetune_real.py" "$K" "$OUT"
  for M in base volgan ft; do
    GAN=-; NET=$OUT/$M.pt; DRAWS=100
    if [ $M = volgan ]; then GAN=$OUT/volgan; NET=$OUT/base.pt; DRAWS=1000; fi
    "$PY" "$HERE/backtest.py" "$GAN" "results/$K/$M.npz" --checkpoint "$NET" \
      --train-data "${WINDOWS}_logiv_return.npy" --processed-dir data/surf_test --prepared-dir data/surf_test \
      --data-dir data --all-m0 --n-scenarios $DRAWS --n-val 100 --rate-table data/implied_rate.csv \
      --device "$([ "$(uname)" = Darwin ] && echo mps || echo cuda:0)" --output "results/$K/$M.csv"
  done
  ;;
compare) "$PY" "$HERE/compare_real.py" results "$HERE/../results/real" ;;
esac
