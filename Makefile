PY ?= python
.PHONY: run test setup
setup:
	python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
run:
	$(PY) -m src.run_all
test:
	$(PY) -m pytest -q
