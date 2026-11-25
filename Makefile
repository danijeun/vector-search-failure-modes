SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

PY ?= python

.PHONY: setup data verify test lint week1 week2 figures reproduce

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

week2:        ## C1 and C2 experiments (about 1.5 hours on 16 cores); each script resumes where it stopped
	$(PY) -u experiments/week2_c2_synthetic.py | tee results/week2/c2_synthetic.log
	$(PY) -u experiments/week2_c1_synthetic.py | tee results/week2/c1_synthetic.log
	$(PY) -u experiments/week2_c1_dbpedia.py   | tee results/week2/c1_dbpedia.log
	$(PY) -u experiments/week2_c2_msmarco.py   | tee results/week2/c2_msmarco.log

figures:
	$(PY) experiments/week1_figures.py
	$(PY) experiments/week2_figures.py

reproduce: verify test week1 week2 figures
