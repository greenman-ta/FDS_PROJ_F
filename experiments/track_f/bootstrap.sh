#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ ! -x .venv/bin/python ]]; then
  bash scripts/install.sh
elif ! .venv/bin/python -c 'import torch, flash_attn; from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; assert torch.__version__.split("+")[0] == "2.8.0"'; then
  # A previous interrupted bootstrap can leave a partial virtual environment.
  bash scripts/install.sh
fi
.venv/bin/python -m pip install -r requirements-eval.txt
exec .venv/bin/python -m experiments.track_f.jobs --spec "$1"
