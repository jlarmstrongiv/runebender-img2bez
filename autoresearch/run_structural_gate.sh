#!/usr/bin/env bash
# Run the focused structural loop on the current checkout, then gate the exact
# archived result against the baseline.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_LABEL="${RUN_LABEL:-current-gate}"

RUN_LABEL="$RUN_LABEL" "$SCRIPT_DIR/run_structural_loop.sh" "$@"

python3 "$SCRIPT_DIR/check_structural_gate.py" "$RUN_LABEL" \
    --require-improved ampersand:0.01 \
    --require-improved s:0.05 \
    --require-not-worse n \
    --require-not-worse O
