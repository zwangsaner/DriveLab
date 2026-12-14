#!/usr/bin/env bash
set -euo pipefail

experiment="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
root="$(cd -- "$experiment/../.." && pwd)"
trial="$root/work_dirs/${experiment##*/}"
mkdir -p -- "$trial"
cd -- "$root"
model_python="${UV_PROJECT_ENVIRONMENT:-$root/.venv}/bin/python"
trackio_python="${TRACKIO_PYTHON-$model_python}"
export MPLCONFIGDIR="$root/.deps/matplotlib"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

exec >>"$trial/queue.log" 2>&1
if (( $# == 0 )); then
    set -- 4000 6000
fi
for step in "$@"; do
    name="to$step"
    run="$trial/$name"
    mkdir -p -- "$run"
    printf '%s Resuming OCC training to %s\n' "$(date -Is)" "$step"
    started_at=$(date +%s.%N)
    "$model_python" -u -m tools train bevformer_pillars \
        "$experiment/$name.py" --work-dir "$run" >"$run/console.log" 2>&1
    mapfile -d '' -t scalars < <(
        find "$run" -mindepth 3 -maxdepth 3 -path '*/vis_data/scalars.json' -newermt "@$started_at" -print0
    )
    if [[ "${#scalars[@]}" -ne 1 || ! -f "$run/iter_$step.pth" ]]; then
        printf '%s Missing checkpoint or unique metric log at %s\n' "$(date -Is)" "$step" >&2
        exit 1
    fi
    printf '%s Finished validation at %s\n' "$(date -Is)" "$step"
    [[ -x "$trackio_python" ]] || continue
    if ! "$trackio_python" "$root/projects/bevformer_pillars/tools/track_training.py" \
        --store "$root/work_dirs/trackio" metrics "${scalars[0]}" \
        --name ab-occ-head-ce-lovasz-20261203 --batch-size 4 --accumulation 5 \
        --preview-config "$run/$name.py" --preview-unit iter --preview-index 0 \
        --model-python "$model_python" >"$run/trackio.log" 2>&1; then
        printf '%s Trackio import needs checking at %s\n' "$(date -Is)" "$step" >&2
    fi
done
printf '%s Finished OCC continuation\n' "$(date -Is)"
