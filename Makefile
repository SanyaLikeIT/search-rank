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

.PHONY: verify-report demo-local setup-research research download-e5 gpu-check build-ann simulate elastic-index elastic-dev track migrate export-job import-results publish-report

setup-research:
	$(PY) -m pip install --only-binary=:all: -c requirements-cpu.lock -r requirements-research.lock
	$(PY) -m pip check

verify-report research download-e5 gpu-check build-ann simulate elastic-index elastic-dev track migrate export-job import-results publish-report:
	$(RUN) $@ $(ARGS)

demo-local:
	$(RUN) demo-local --profile local --source $(SOURCE)
	$(MAKE) demo PROFILE=local

.PHONY: setup-gpu cuda-check
setup-gpu:
	$(PY) -m pip install --target .venv-gpu --no-deps --only-binary=:all: -r requirements-gpu.lock

cuda-check:
	PYTHONPATH=$(CURDIR)/.venv-gpu:$(PYTHONPATH) LD_LIBRARY_PATH=$(CURDIR)/.venv-gpu/nvidia/cu13/lib:$(CURDIR)/.venv-gpu/nvidia/cudnn/lib:$(LD_LIBRARY_PATH) $(RUN) gpu-check $(ARGS)

STACK ?= search
.PHONY: up stop diagnose resume services-test
up:
	docker compose --profile $(STACK) up -d --build --wait
stop:
	docker compose --profile $(STACK) stop
diagnose:
	docker compose --profile $(STACK) ps
	docker compose --profile $(STACK) logs --tail 35
resume:
	docker compose --profile $(STACK) up -d --wait
services-test:
	LAB_INTEGRATIONS=$(INTEGRATIONS) $(PY) -m pytest -q tests/test_services.py
