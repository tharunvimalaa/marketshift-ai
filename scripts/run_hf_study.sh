#!/usr/bin/env bash
# Everything after training: freeze selection once, then score, calibrate, simulate, transfer.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -W ignore"
$PY scripts/prepare_data.py --which hf
[ -f artifacts/selection_hf.json ] || $PY scripts/select_model.py --dataset hf
$PY scripts/verify_native.py
$PY scripts/predict.py --dataset hf --family baseline
$PY scripts/predict.py --dataset hf --family neural --models $($PY -c "import json;print(*[m for v in json.load(open('artifacts/selection_hf.json'))['families'].values() for m in v])")
$PY scripts/evaluate.py --dataset hf
$PY scripts/calibrated_comparison.py --dataset hf
$PY scripts/simulate.py
$PY scripts/fewshot.py
$PY scripts/generate_report.py
