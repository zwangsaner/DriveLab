#!/usr/bin/env bash
set -euo pipefail

experiment="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
root="$(cd -- "$experiment/../.." && pwd)"
trial="$root/work_dirs/${experiment##*/}"
mkdir -p -- "$trial"
run="$trial/weighted"
cd -- "$root"
python="${UV_PROJECT_ENVIRONMENT:-$root/.venv}/bin/python"
trackio_python="${TRACKIO_PYTHON-$python}"

export MPLCONFIGDIR="$root/.deps/matplotlib"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p -- "$run"
started_at=$(date +%s.%N)
"$python" -u -m tools train bevformer_pillars "$experiment/panobench_weighted.py" \
    --work-dir "$run" --cfg-options default_hooks.checkpoint.interval=2000 "$@" >"$run/console.log" 2>&1

mapfile -d '' -t scalars < <(
    find "$run" -mindepth 3 -maxdepth 3 -path '*/vis_data/scalars.json' -newermt "@$started_at" -print0
)
if [[ "${#scalars[@]}" -ne 1 ]]; then
    printf 'Expected one scalar log in %s, found %s.\n' "$run" "${#scalars[@]}" >&2
    exit 1
fi
[[ -x "$trackio_python" ]] || exit 0
"$trackio_python" "$root/projects/bevformer_pillars/tools/track_training.py" \
    --store "$root/work_dirs/trackio" metrics "${scalars[0]}" \
    --name finetune-occ-weighted-20261202 --batch-size 4 --accumulation 5 \
    --preview-config "$run/panobench_weighted.py" --preview-unit iter --model-python "$python"
