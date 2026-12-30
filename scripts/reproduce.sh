#!/usr/bin/env bash
# Regenerate every headline result from the released SAC checkpoints and
# compare it with reference_results/.
#
#   make reproduce              # unpack checkpoints if missing, run, verify
#   SKIP_FETCH=1 make reproduce # use checkpoints already under checkpoints/
#
# SAC policies are loaded from the release (300k steps each; retrain with
# configs/release/*.yaml if you want to). Deep hedgers are retrained from fixed
# seeds (26 networks), so the full run takes a few hours on a CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

ckpt() {
  local dir
  dir=$(ls -d checkpoints/"$1"_* 2>/dev/null | sort | tail -n 1 || true)
  if [[ -z "$dir" ]]; then
    echo "No checkpoint matching checkpoints/$1_*" >&2
    exit 1
  fi
  echo "$dir"
}

if [[ -z "${SKIP_FETCH:-}" ]] && ! ls -d checkpoints/sac_p0_* >/dev/null 2>&1; then
  echo "==> Unpacking release artifacts"
  python scripts/fetch_release.py
fi

P0=$(ckpt sac_p0)
RA003=$(ckpt sac_ra0p03)
RA03=$(ckpt sac_ra0p3)
RA3=$(ckpt sac_ra3)

echo "==> [1/6] SAC vs BS delta, accounting-fixed environment (RESULTS: Accounting fix)"
python -m src.evaluation.evaluate \
  --checkpoint "$P0/best_model.zip" --vecnorm "$P0/best_vecnorm.pkl" \
  --config configs/release/sac_p0.yaml --n-episodes 1000 \
  --output-dir results/p0_eval_1000

echo "==> [2/6] Cost-versus-risk frontier"
python -m experiments.frontier --deep-lams 0.03 0.3 3 --deep-cvar \
  --ww-gammas 0.01 0.1 1 10 100 1000 --n-episodes 1000 \
  --sac "0=$P0" --sac "0.03=$RA003" --sac "0.3=$RA03" --sac "3=$RA3" \
  --output results/frontier

echo "==> [3/6] Heston / Merton with option hedging"
python -m experiments.model_hedging --models heston merton --n-episodes 1000 \
  --output results/model_hedging

echo "==> [4/6] Real-data backtest (S&P 500 / VIX, 2009-2018)"
python -m experiments.real_data --output results/real_data

echo "==> [5/6] Holm-corrected paired tests over the sigma x kappa grid"
python -m experiments.robustness_tests \
  --deep results/frontier/dh_mv3.pt results/frontier/dh_cvar.pt \
  --ww-gamma 10 100 --sac "3=$RA3" --n-episodes 500 \
  --output results/robustness_tests

echo "==> [6/6] Comparing with reference_results/"
python scripts/verify_results.py
