PYTHON ?= python3
VENV ?= .venv
PY = $(VENV)/bin/python
PROFILE ?= local
SOURCE ?= amazon
INPUT ?= data/$(SOURCE)
FLAGS ?=
export PYTHONPATH := $(CURDIR)/src
RUN = $(PY) -m searchrank
ARGS = --profile $(PROFILE) --source $(SOURCE) --input "$(INPUT)" $(FLAGS)

.PHONY: setup doctor smoke data index train benchmark reproduce full test lint demo api load sweep download models clean-generated

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --only-binary=:all: -r requirements-cpu.lock
	$(PY) -m pip check

download:
	$(PY) -m searchrank.download $(SOURCE)

models:
	$(PY) -m searchrank.download dense cross

doctor smoke:
	$(RUN) $@

data index train benchmark load sweep clean-generated:
	$(RUN) $@ $(ARGS)

reproduce:
	$(RUN) reproduce --dense --stem --cross 20 $(ARGS)

full:
	$(RUN) reproduce --profile full --dense --stem --cross 20 --source $(SOURCE) --input "$(INPUT)" $(FLAGS)

test:
	$(PY) -m pytest -q

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

demo: PROFILE = fixture
demo:
	SEARCHRANK_PROFILE=$(PROFILE) SEARCHRANK_SOURCE=$(SOURCE) $(PY) -m streamlit run app/lab.py --server.address=127.0.0.1 --server.headless=true --browser.gatherUsageStats=false

api:
	$(RUN) serve $(ARGS)
