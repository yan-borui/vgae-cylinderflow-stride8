#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
py=${PYTHON:-python}
action=${1:-}
: "${DATA_DIR:?Set an absolute shared data directory}"
[[ $DATA_DIR == /* ]] || exit 2
export RAW_DATA_DIR=${RAW_DATA_DIR:-$DATA_DIR.raw}
export AIRFOIL_MESH=${AIRFOIL_MESH:-remesh}
if [[ $action == data ]]; then
    mkdir -p "$DATA_DIR"
    "$py" -m airfoil_data.ensure --raw-dir "$RAW_DATA_DIR" --output-dir "$DATA_DIR"
    exec "$py" -m vgae_cf.portable_lock --wait --lock "$DATA_DIR/.vgae-graphs.lock" -- \
        "$py" -m vgae_cf prepare --data "$DATA_DIR"
fi
case "$action" in
    train|resume|export|test) ;;
    *) echo 'Usage: bash scripts/unified_vgae_4gpu.sh data|train|resume|export|test' >&2; exit 2 ;;
esac
: "${RESULT_ROOT:?Set an absolute run directory}"
[[ $RESULT_ROOT == /* && -f $DATA_DIR/graph_inventory.json ]] || { echo 'Run data first and use absolute paths.' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#devices[@]} == 4 ]] || exit 2
if [[ $action == train ]]; then
    mkdir -p "$(dirname "$RESULT_ROOT")"
    mkdir "$RESULT_ROOT"
else
    [[ -f $RESULT_ROOT/latest.pt ]] || { echo 'Missing latest.pt' >&2; exit 2; }
fi
run=("$py" -m vgae_cf.portable_lock --lock "$RESULT_ROOT/.unified.lock" --
     "$py" -m torch.distributed.run --standalone --nproc_per_node=4 --module)
if [[ $action == test ]]; then
    [[ -f $RESULT_ROOT/export/native_acceptance.json && -f $RESULT_ROOT/best.pt ]] || exit 2
    module=tools.evaluate_test
    test_dir=${TEST_DIR:-$DATA_DIR.test65}
    raw_test=${RAW_TEST_ROOT:-$DATA_DIR.test-raw}
    "$py" scripts/download_test.py --dataset airfoil --raw-root "$raw_test"
    "$py" -m mgn_data.prepare_test --dataset airfoil --raw-dir "$raw_test/airfoil" \
        --train-manifest "$DATA_DIR/airfoil_stride8_65frames_manifest.json" --output-dir "$test_dir"
    extra=(--test-data-dir "$test_dir")
    exec "${run[@]}" "$module" --run "$RESULT_ROOT" --data "$DATA_DIR" \
        --environment "$RESULT_ROOT/environment.json" "${extra[@]}" --output "${EVAL_DIR:-$RESULT_ROOT/test100}"
fi
"${run[@]}" vgae_cf.unified "$action" --data "$DATA_DIR" --output "$RESULT_ROOT" \
    2>&1 | tee -a "$RESULT_ROOT/$action.log"
