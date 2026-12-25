SHELL := /bin/bash
.DEFAULT_GOAL := help
PROFILE ?= local
DATASET ?= hf
export PATH := $(CURDIR)/.venv/bin:$(PATH)
PY := .venv/bin/python -W ignore

help: ## list commands
	@grep -hE '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "%-16s %s\n", $$1, $$2}'

setup: ## install Python, native and frontend dependencies
	uv sync
	./scripts/setup_native.sh
	cd frontend && npm ci
doctor: ## check toolchain, resources, data and configuration
	$(PY) scripts/doctor.py

cpp-build: ## optimised native build and Python bindings
	cmake --preset release && cmake --build --preset release
cpp-test: cpp-build ## native unit tests
	.venv/bin/ctest --test-dir build/release --output-on-failure
cpp-sanitize: ## native tests under ASan+UBSan and TSan
	for p in asan tsan; do cmake --preset $$p && cmake --build --preset $$p --target marketshift_tests && ./build/$$p/marketshift_tests || exit 1; done
cpp-benchmark: cpp-build ## native microbenchmarks
	./build/release/marketshift_bench

smoke: cpp-build ## synthetic end-to-end pipeline (offline, no GPU)
	$(PY) scripts/smoke.py

download: ## fetch public datasets for PROFILE
	$(PY) scripts/download_data.py --profile $(PROFILE)
collect-live: ## record public Coinbase data for 10 minutes
	$(PY) scripts/collect_live.py
prepare: cpp-build ## raw files to features, targets, books, quality report
	$(PY) scripts/prepare_data.py --profile $(PROFILE)
baselines: ## statistical models and LightGBM (DATASET=hf|hourly)
	$(PY) scripts/train_baselines.py --profile $(PROFILE) --dataset $(DATASET)
train: ## tune and train TCN, transformer, LSTM
	$(PY) scripts/train_models.py --profile $(PROFILE) --dataset $(DATASET) --trials 8 --tune-stride 8
optimize: train ## alias: the validation search is part of `train`
pretrain: ## self-supervised objectives and label-efficiency study
	$(PY) scripts/pretrain.py --profile $(PROFILE)
export-onnx: ## export candidates, verify C++ parity, freeze model selection
	$(PY) scripts/select_model.py --profile $(PROFILE) --dataset $(DATASET)
calibrate: evaluate ## alias: calibration is part of `evaluate`
evaluate: ## score frozen models, calibrate, analyse regimes and abstention
	$(PY) scripts/predict.py --profile $(PROFILE) --dataset $(DATASET) --family baseline
	$(PY) scripts/predict.py --profile $(PROFILE) --dataset $(DATASET) --family neural
	$(PY) scripts/evaluate.py --profile $(PROFILE) --dataset $(DATASET)
	$(PY) scripts/calibrated_comparison.py --profile $(PROFILE) --dataset $(DATASET)
native-inference: cpp-build ## event-to-forecast in one native process on a recorded session
	./build/release/marketshift forecast --model artifacts/onnx/hf/$$($(PY) -c "import json;print(json.load(open('artifacts/selection_hf.json'))['deployed'])").onnx \
	  --book data/raw/tardis/coinbase/incremental_book_L2/2026-01-01/BTC-USD.csv.gz --trades data/raw/tardis/coinbase/trades/2026-01-01/BTC-USD.csv.gz --output artifacts/native_forecast.csv
simulate: cpp-build ## execution-policy study
	$(PY) scripts/simulate.py --profile $(PROFILE)
benchmark: cpp-build ## all performance measurements
	$(PY) scripts/benchmark.py
report: ## figures and result tables from saved artifacts
	$(PY) scripts/generate_report.py

api: ## serve the API (and built UI) on http://127.0.0.1:8000
	$(PY) -m uvicorn marketshift.api.app:app --app-dir src --host 127.0.0.1 --port 8000
frontend: ## Vite dev server on http://localhost:5173
	cd frontend && npm run dev
demo: cpp-build ## build the UI and serve it; creates synthetic results if missing
	@test -f artifacts/smoke/simulations/summary.json || $(PY) scripts/smoke.py
	cd frontend && npm run build
	$(MAKE) api

lint: ## ruff, clang-format and TypeScript checks
	.venv/bin/ruff check src scripts tests
	.venv/bin/clang-format --dry-run -Werror $$(git ls-files 'cpp/*.hpp' 'cpp/*.cpp')
	cd frontend && npm run typecheck && npm run lint
test: cpp-test ## native, Python and frontend unit tests
	$(PY) -m pytest -q
	cd frontend && npm test
e2e: ## browser tests against the real API
	cd frontend && npm run e2e

docker-check: ## show and scan exactly what a Docker build would receive
	$(PY) scripts/release_guard.py docker
docker: docker-check ## build the synthetic demo image, after the check
	docker compose build
public-copy: ## build the publishable folder, for example OUT=../marketshift-public
	$(PY) scripts/release_guard.py public --out "$(OUT)"

.PHONY: $(shell grep -hoE '^[a-z0-9-]+' $(MAKEFILE_LIST))
