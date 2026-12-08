#!/usr/bin/env bash
# Usage: ./run.sh register_a.csv register_b.csv matches.csv
# Runs the whole pipeline: single process, single thread, offline.
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "usage: $0 register_a.csv register_b.csv matches.csv" >&2
    exit 2
fi

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Pick the first interpreter that really runs and is Python >= 3.8 ($PYTHON overrides).
PY=""
for cand in "${PYTHON:-}" python3 python; do
    [ -n "$cand" ] || continue
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
        PY="$cand"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "error: no working Python >= 3.8 found (see SETUP.md)" >&2
    exit 1
fi

# Fixed hash seed + 1 thread for any native library -> same output every run, one core.
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

exec "$PY" "$DIR/src/main.py" "$@"
