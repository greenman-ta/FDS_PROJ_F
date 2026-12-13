#!/usr/bin/env bash
# Track F run C (LoRA on run A's or B's configuration: --source run_a|run_b); waits for the workflow lock.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -n "${TRACK_F_PYTHON:-}" ]]; then
  python_bin="$TRACK_F_PYTHON"
elif [[ -x .venv/bin/python ]]; then
  python_bin=.venv/bin/python
else
  python_bin="${PYTHON_BIN:-python3.12}"
fi
exec "$python_bin" -m experiments.track_f.run_c_lora "$@"
