# vital-detection pipeline. Run `make help` for the list of targets.
PY ?= .venv/bin/python
JOBS ?= 4
export PYTHONUNBUFFERED=1

.PHONY: help setup data split preprocess tune train evaluate replay dashboard demo test notebooks screenshots all

help:
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup: ## create .venv and install the package (CPU torch)
	uv venv -q --allow-existing .venv --python 3.12
	uv pip install -q --python $(PY) --index-strategy unsafe-best-match \
		--extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

data: ## download + extract the dataset (~6 GB) and preprocess it
	$(PY) scripts/download_data.py
	$(MAKE) preprocess

preprocess: ## demodulate radar + compute references -> data/processed/*.npz
	$(PY) -m breathing_detection.preprocess --jobs $(JOBS)

split: ## (re)create data/split.json (fixed seed)
	$(PY) -m breathing_detection.split

tune: ## tune the classical pipeline on training subjects (grouped CV)
	$(PY) -m breathing_detection.tune --jobs $(JOBS)

train: tune ## tune classical methods, then train the ML models (training subjects only)
	$(PY) -m breathing_detection.ml.train --jobs $(JOBS)

evaluate: ## run all 9 methods on the 6 test subjects (streaming) -> results/
	$(PY) -m breathing_detection.evaluate --jobs $(JOBS)
	$(PY) -m breathing_detection.replay --jobs $(JOBS)

replay: ## (re)build only the dashboard replay cache
	$(PY) -m breathing_detection.replay --jobs $(JOBS)

dashboard: ## interactive replay of the test recordings
	$(PY) -m streamlit run app/dashboard.py

DEMO_SUBJECT ?= GDN0003
demo: ## dashboard demo without the full dataset: one test subject (~2 GB download), committed models/results
	$(PY) scripts/download_data.py --subjects $(DEMO_SUBJECT)
	$(PY) -m breathing_detection.preprocess --jobs $(JOBS) --subjects $(DEMO_SUBJECT)
	$(PY) -m breathing_detection.replay --jobs $(JOBS) --subjects $(DEMO_SUBJECT)
	$(PY) -m streamlit run app/dashboard.py

notebooks: ## execute the notebooks in place
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

screenshots: ## README screenshots of the dashboard (needs Node Playwright)
	node scripts/screenshots.mjs

test: ## unit tests (synthetic data; no dataset needed)
	$(PY) -m pytest

all: data train evaluate ## everything: download, tune + train, evaluate
