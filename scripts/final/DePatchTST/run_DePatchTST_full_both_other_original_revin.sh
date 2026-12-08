#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

export REVIN_MODE_POLICY=full_both_others_original
export CONFIGS="Full-cal Full-cross Full-cross-global"
export LOG_ROOT="${LOG_ROOT:-$REPO_ROOT/logs/DePatchTST/no_full_original_revin}"

exec bash "$SCRIPT_DIR/run_all_DePatchTST.sh"
