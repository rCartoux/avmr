#!/usr/bin/env bash
# Run all 12 synthetic configurations, then summarize unless --simulations-only.
set -euo pipefail
cd "$(dirname "$0")"

out_dir=output/synthetic
extra=()
simulations_only=false
for arg in "$@"; do
  case "$arg" in
    --smoke-test)
      out_dir=output/synthetic/smoke
      extra=(--n-profiles 2 --chunk 1 --n-calibration 10)
      ;;
    --simulations-only) simulations_only=true ;;
    *) echo "Usage: $0 [--smoke-test] [--simulations-only]" >&2; exit 2 ;;
  esac
done

WORKERS=${WORKERS:-4}
# One BLAS thread per worker process (the workers already run in parallel).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out_dir/logs"

run() {
  local name=$1; shift
  echo "=== $name ($(date '+%H:%M:%S'))"
  .venv/bin/python run_experiments.py --workers "$WORKERS" "$@" "${extra[@]}" \
    -o "$out_dir/experiments_$name.npz" > "$out_dir/logs/$name.log" 2>&1
  tail -1 "$out_dir/logs/$name.log"
}

for c in ic strict_blocs iwo iwo_blocs; do run "${c}_n1000_tau" --culture "$c" --n-voters 1000; done
for c in ic strict_blocs; do run "${c}_n1001_tau" --culture "$c" --n-voters 1001; done
for c in strict_blocs iwo_blocs; do run "${c}_n1000_alpha" --culture "$c" --sweep alpha; done
for c in ic strict_blocs iwo iwo_blocs; do run "${c}_n10000_tau" --culture "$c" --n-voters 10000; done

if "$simulations_only"; then exit 0; fi

echo "=== summary ($(date '+%H:%M:%S'))"
.venv/bin/python summarize_experiments.py --input "$out_dir/experiments_*.npz" \
  --out-dir "$out_dir" > "$out_dir/logs/summary.log" 2>&1
echo "=== done ($(date '+%H:%M:%S'))"
