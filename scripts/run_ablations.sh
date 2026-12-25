#!/usr/bin/env bash
# Feature-group ablation on validation data: one TCN per variant with tuned settings, identical seeds and epochs.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { tag=$1; shift; .venv/bin/python -W ignore scripts/train_models.py --dataset hf --arch tcn --seeds "${SEEDS:-2}" --epochs 6 "--tag=-abl_$tag" ${@:+--drop-group "$@"} | tail -"${SEEDS:-2}"; }
run control
run depth imb_ log_usd_ conc_
run flow ofi_ flow_ log_trades_ microprice_
run returns_vol ret_ log_rv_ autocorr_
run spread log_spread spread_cv
run activity_time log_updates_ staleness tod_
run current_cost log_cost_
