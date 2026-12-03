# ÇORAK: Phase 2 steps and the final model. Run from the repository root; `make help` lists the targets.
# Phase 1 (s01-s22) needs Earth Engine and runs script by script, see README.md.
PY ?= $(CURDIR)/.venv/bin/python
RUN = cd src && $(PY)

.PHONY: help setup test selftest dl-dataset dl-cv d3 search final-select final-product web serve

help:
	@grep -E '^[a-z0-9-]+:.*##' Makefile | sed 's/:.*##/ -/'

setup: ## create .venv with Python 3.12 and the pinned packages (needs uv)
	uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

test: ## pytest (data-dependent tests skip when data/ is absent)
	$(PY) -m pytest

selftest: ## built-in self-tests of the D1/D2, D3 and search scripts (D1/D2 and D3 need data/dl)
	$(RUN) s27_search.py selftest && $(PY) s26_dl_models.py selftest && $(PY) s26d_d3_model.py selftest

dl-dataset: ## D1/D2 arrays -> data/dl/corak_dl.npz
	$(RUN) s25_dl_dataset.py

dl-cv: ## D1/D2 GRU cross-validation (run once; declared in docs/spec.md)
	$(RUN) s26_dl_models.py run

d3: ## D3: Earth Engine probe, 90 m NDVI/LST fetch, patch-CNN cross-validation
	$(RUN) s26b_d3_probe.py && $(PY) s26c_d3_data.py fetch && $(PY) s26d_d3_model.py run

search: ## exploratory search E, rounds 1-3 (each declared and run once)
	$(RUN) s27_search.py run && $(PY) s27_search.py run2 && $(PY) s27_search.py run3

final-select: ## declared selection over rounds 1-3 (freeze and test already ran once and refuse to rerun)
	$(RUN) s28_final_model.py select

final-product: ## monthly and season model maps + CSV from the frozen model
	$(RUN) s28_final_model.py product

web: ## rebuild web/data from outputs/maps
	$(PY) web/build_tiles.py

serve: ## serve the web map at http://localhost:8765
	$(PY) -m http.server 8765 --directory web
