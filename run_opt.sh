#!/bin/bash
set -euo pipefail

OUT_DIR="/home/yi/chip/output"
LOG_FILE="$OUT_DIR/run.log"

mkdir -p "$OUT_DIR"
: > "$LOG_FILE"

/usr/bin/python3 /home/yi/chip/thermal_aware_3d_optimizer.py "$@" --out "$OUT_DIR" --simulated-annealing |& tee "$LOG_FILE"
