PY ?= python

.PHONY: setup data verify test lint week1 figures reproduce

setup:        ## install pinned dependencies and the package in editable mode
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps
	$(PY) -m pip install ruff

data:         ## download the MS MARCO embeddings (about 2.1 GB) and verify checksums
	$(PY) scripts/download_data.py

verify:       ## verify downloaded data only
	$(PY) scripts/download_data.py --verify

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests experiments scripts

week1:        ## Week 1 baseline (about 10 to 20 min on 16 cores) and LSH tuning (about 5 min)
	$(PY) experiments/week1_baseline.py
	$(PY) experiments/week1_lsh_tuning.py

figures:
	$(PY) experiments/week1_figures.py

reproduce: verify test week1 figures
