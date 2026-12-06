#!/usr/bin/env bash
set -euo pipefail

trial="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$trial/../.." && pwd)"
run="$trial/calibrated"
cd -- "$root"
python="${UV_PROJECT_ENVIRONMENT:-$root/.venv}/bin/python"
trackio_python="${TRACKIO_PYTHON-$root/../AccelEngine/.venv/bin/python}"
split=val
case "${1-}" in
    val|test) split=$1; shift ;;
esac

export MPLCONFIGDIR="$root/.deps/matplotlib"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p -- "$run"
started_at=$(date +%s.%N)
"$python" -u -m bevformer_pillars.tools.test "$trial/panobench_calibrated.py" \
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
"$trackio_python" "$root/bevformer_pillars/tools/track_training.py" \
    --store "$root/work_dirs/trackio" metrics "${scalars[0]}" \
    --name eval-occ-calibrated-20261202 --batch-size 1 \
    --preview-config "$run/panobench_calibrated.py" --preview-unit iter --model-python "$python"
