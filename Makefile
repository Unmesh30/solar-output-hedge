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

# M1 volume model (fit, 50,000-path simulation, validation), M4 revenue, M2-M3
# pricing, M5-M6 hedging and basis risk, M7 sensitivities. Order matters: pricing
# needs the ticks from the revenue step.
analysis:
	$(PY) $(SCRIPTS)/fit_volume_model.py
	$(PY) $(SCRIPTS)/run_revenue.py
	$(PY) $(SCRIPTS)/price_contracts.py
	$(PY) $(SCRIPTS)/run_hedging.py
	$(PY) $(SCRIPTS)/run_sensitivity.py

figures:
	$(PY) $(SCRIPTS)/make_validation_figures.py
	$(PY) $(SCRIPTS)/make_figures.py

test:
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check src scripts tests
	.venv/bin/ruff format --check src scripts tests

# Phase 1 feasibility probes: one PVGIS call and one Energy-Charts call, both
# cached under data/raw/, so a re-run makes no network requests.
phase1:
	$(PY) $(SCRIPTS)/phase1_probe.py
