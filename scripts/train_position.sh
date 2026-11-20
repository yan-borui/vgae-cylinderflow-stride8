#!/usr/bin/env bash
set -euo pipefail

variant=${1:-}
case "$variant" in
    plain|rope) shift ;;
    *) echo "Usage: bash scripts/train_position.sh {plain|rope} [--resume|--retry-initial|--acceptance|--evaluate OUTPUT|--export]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
export DATA_DIR=${DATA_DIR:-"$PWD/data/stride8"}
export CAMPAIGN_DIR=${POSITION_ROOT:-"$PWD/runs/cylinderflow_position"}
export ENV_PROFILE=${ENV_PROFILE:-"$CAMPAIGN_DIR/environment.json"}
export ACCEPTANCE_DIR=${ACCEPTANCE_DIR:-"$CAMPAIGN_DIR/acceptance"}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0,1,2,3}
py=${PYTHON:-python}
run="$CAMPAIGN_DIR/runs/$variant"

case "${1:-}" in
    --export)
        [[ $# == 1 ]] || { echo "--export takes no further arguments" >&2; exit 2; }
        exec "$py" -m vgae_cf export-position --run "$run" ;;
    --evaluate)
        [[ $# == 2 ]] || { echo "--evaluate requires a new output directory" >&2; exit 2; }
        exec "$py" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
            --module vgae_cf evaluate --run "$run" --data "$DATA_DIR" \
            --environment "$ENV_PROFILE" --output "$2" ;;
esac

"$py" -m vgae_cf prepare-position --data "$DATA_DIR"
if [[ ${1:-} == --acceptance ]]; then
    shift
    exec bash scripts/acceptance_4gpu.sh "$variant" "$@"
fi
exec bash scripts/run_4gpu.sh "$variant" "$@"
