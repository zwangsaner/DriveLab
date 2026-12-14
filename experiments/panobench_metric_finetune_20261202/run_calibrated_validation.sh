#!/usr/bin/env bash
set -euo pipefail

experiment="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
root="$(cd -- "$experiment/../.." && pwd)"
trial="$root/work_dirs/${experiment##*/}"
mkdir -p -- "$trial"
run="$trial/calibrated"
cd -- "$root"
python="${UV_PROJECT_ENVIRONMENT:-$root/.venv}/bin/python"
trackio_python="${TRACKIO_PYTHON-$python}"
split=val
case "${1-}" in
    val|test) split=$1; shift ;;
esac

export MPLCONFIGDIR="$root/.deps/matplotlib"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p -- "$run"
started_at=$(date +%s.%N)
"$python" -u -m tools test bevformer_pillars "$experiment/panobench_calibrated.py" \
    "$@" --split "$split" --work-dir "$run" >"$run/console.log" 2>&1

if [[ "$split" == test ]]; then
    # MMEngine's TestLoop writes one metrics JSON in the timestamp directory.
    mapfile -d '' -t metrics < <(
        find "$run" -mindepth 2 -maxdepth 2 -type f -name '*.json' -newermt "@$started_at" -print0
    )
    if [[ "${#metrics[@]}" -ne 1 || ! -s "${metrics[0]}" ]]; then
        printf 'Expected one test metrics file in %s.\n' "$run" >&2
        exit 1
    fi
    exit 0
fi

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
    --name eval-occ-calibrated-20261202 --batch-size 1 \
    --preview-config "$run/panobench_calibrated.py" --preview-unit iter --model-python "$python"
