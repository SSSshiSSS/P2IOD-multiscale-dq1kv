#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -f "$ROOT/configs/paths.local.sh" ]]; then source "$ROOT/configs/paths.local.sh"; fi
exec "${PYTHON_BIN:-python}" "$ROOT/scripts/run_experiment.py" --method multiscale_mlp_dq_1kv "$@"
