#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Preview only: DRY_RUN=1 bash run_external_generalization_suite.sh
source ./_tools/eloc_preview.sh || exit 2
root="${1:-runs/external_generalization_s1}"
eloc_preview 1 audit A6,hard,persistent,global,spatial gpus 0,1 output "$root" || exit 2
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u audit_external_generalization.py prepare --root "$root"
worker() {
    local gpu="$1"
    shift
    local arm
    for arm in "$@"; do
        echo "GPU $gpu: $arm"
        CUDA_VISIBLE_DEVICES="$gpu" python -u audit_external_generalization.py evaluate --root "$root" --arm "$arm" > "$root/$arm.log" 2>&1 || {
            echo "FAILED $arm; inspect $root/$arm.log" >&2
            return 1
        }
    done
}
worker 0 A6 hard persistent &
p0=$!
worker 1 global spatial &
p1=$!
s0=0; s1=0
wait "$p0" || s0=$?
wait "$p1" || s1=$?
if (( s0 != 0 || s1 != 0 )); then
    echo "Audit incomplete; preserve existing outputs. GPU workers: $s0 $s1" >&2
    exit 1
fi
python -u audit_external_generalization.py summarize --root "$root" | tee "$root/summary.txt"
echo "All five frozen checkpoints evaluated. No training or checkpoint selection."
