# vital-detection pipeline. Run `make help` for the list of targets.
PY ?= .venv/bin/python
export PYTHONUNBUFFERED=1

.PHONY: help setup data split preprocess tune train evaluate dashboard test notebooks screenshots all

help:
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup: ## create .venv and install the package (CPU torch)
	uv venv -q .venv --python 3.12
	uv pip install -q --python $(PY) --index-strategy unsafe-best-match \
		--extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

data: ## download + extract the dataset (~6 GB) and preprocess it
	$(PY) scripts/download_data.py
	$(MAKE) preprocess

split: ## (re)create data/split.json (fixed seed)
	$(PY) -m breathing_detection.split

test: ## run the unit tests (synthetic data; no dataset needed)
	$(PY) -m pytest

preprocess: ## demodulate radar + compute references -> data/processed/*.npz
	$(PY) -m breathing_detection.preprocess --jobs 4
