#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# != 2 )); then
    echo "Usage: bash scripts/airfoil_mesh.sh fixed|remesh data|prepare|train|resume" >&2
    exit 2
fi
export AIRFOIL_MESH=$1
action=$2
case "$AIRFOIL_MESH" in fixed|remesh) ;; *) echo "Unknown mesh $1" >&2; exit 2;; esac
: "${EXPERIMENT_ROOT:?Set EXPERIMENT_ROOT to the absolute shared experiment directory}"
export RAW_DATA_DIR=${RAW_DATA_DIR:-${RAW_ROOT:-$EXPERIMENT_ROOT/raw}/airfoil}
variant="$EXPERIMENT_ROOT/airfoil/$AIRFOIL_MESH"
export DATA_DIR="$variant/data"
method=vgae
export RESULT_ROOT="$variant/runs/$method"
py=${PYTHON:-python}
if [[ "$action" == data ]]; then
    exec bash scripts/airfoil_4gpu.sh data
fi
exec bash scripts/airfoil_4gpu.sh "$action"
