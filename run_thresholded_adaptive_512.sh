#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

exec "${PYTHON:-python3}" scripts/experiment_launcher.py \
	train \
	experiments/xray-garments/thresholded-adaptive-512-v1.yaml \
	"$@"
