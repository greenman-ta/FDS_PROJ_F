#!/usr/bin/env bash
# Post-hoc MultiBLiMP-ita evaluation; waits for the Track F workflow lock.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -n "${TRACK_F_PYTHON:-}" ]]; then
  python_bin="$TRACK_F_PYTHON"
elif [[ -x .venv/bin/python ]]; then
  python_bin=.venv/bin/python
else
  python_bin="${PYTHON_BIN:-python3.12}"
fi
exec "$python_bin" -m experiments.track_f.posthoc_multiblimp "$@"
