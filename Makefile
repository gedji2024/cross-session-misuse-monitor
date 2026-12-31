# One-command entry points. Every target runs on CPU; no paid service is used.
PY ?= python
export OMP_NUM_THREADS ?= 1

.PHONY: install lint test smoke recompute data features tune evaluate audit report reproduce paper

install:            ## package with development and model extras
	$(PY) -m pip install -e ".[dev,models]"

lint:
	ruff check src tests scripts
	mypy src

test:
	pytest -q

smoke:              ## end-to-end run on a synthetic corpus (no download, numbers are meaningless)
	csmm smoke

recompute:          ## recompute every reported number from the committed per-incident outputs
	csmm report --split test
	csmm report --split dev_val

data:               ## pinned FragBench clone (CC-BY-4.0); nothing from it is committed
	csmm fetch

features: data      ## embeddings and guard scores (about 2 h on 4 CPU cores)
	csmm features

tune: features      ## dev-train fitting and dev-validation selection (development families only)
	csmm tune --workers 2

evaluate:           ## frozen configurations on the held-out families (needs results/freeze.json)
	csmm evaluate --split test

audit:
	csmm dataset-audit
	csmm audit --split dev_val --streams 60
	csmm audit --split test --streams 100

report:
	csmm report --split test

reproduce: features ## full pipeline from the pinned data to the tables and the figure
	csmm tune --workers 2
	csmm evaluate --split dev_val --conditions k4
	csmm evaluate --split test
	$(MAKE) audit
	csmm report --split test

paper:              ## needs tectonic (https://tectonic-typesetting.github.io)
	cd paper && tectonic paper.tex
