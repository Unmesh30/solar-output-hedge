PY := .venv/bin/python
SCRIPTS := scripts

.PHONY: all data analysis figures test lint phase1

all: data analysis figures test

# PVGIS series and prices are read from data/raw/ when cached, so a re-run makes
# no network requests. A fresh price download takes about 5 minutes (2 requests
# per minute allowed by Energy-Charts).
data:
	$(PY) $(SCRIPTS)/download_pvgis.py
	$(PY) $(SCRIPTS)/download_prices.py
	$(PY) $(SCRIPTS)/build_datasets.py

analysis:
	@echo "analysis: added in Phases 3-4"

figures:
	@echo "figures: added in Phase 4"

test:
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check src scripts tests
	.venv/bin/ruff format --check src scripts tests

# Phase 1 feasibility probes: one PVGIS call and one Energy-Charts call, both
# cached under data/raw/, so a re-run makes no network requests.
phase1:
	$(PY) $(SCRIPTS)/phase1_probe.py
