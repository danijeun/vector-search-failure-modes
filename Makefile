SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

PY ?= python

.PHONY: setup data verify test lint week1 week2 week3 week4 figures reproduce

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
	$(PY) experiments/week2_c2_synthetic.py
	$(PY) experiments/week2_c1_synthetic.py
	$(PY) experiments/week2_c1_dbpedia.py
	$(PY) experiments/week2_c2_msmarco.py

week3:        ## mechanisms and mitigations (about 2 hours on 16 cores); timed runs go one at a time
	$(PY) experiments/week3_lsh_rho.py
	$(PY) experiments/week3_mechanism.py
	$(PY) experiments/week3_m2_multiprobe.py
	$(PY) experiments/week3_m3_hnsw.py
	$(PY) experiments/week3_m1_pca.py

week4:        ## size (C3), search paths and centering, combined HNSW mitigation (about 1.5 hours on 16 cores); timed runs go one at a time
	$(PY) experiments/week4_c3_size.py
	$(PY) experiments/week4_paths.py
	$(PY) experiments/week4_m3_combined.py

figures:
	$(PY) experiments/week1_figures.py
	$(PY) experiments/week2_figures.py
	$(PY) experiments/week3_figures.py
	$(PY) experiments/week4_figures.py

reproduce: verify test week1 week2 week3 week4 figures
