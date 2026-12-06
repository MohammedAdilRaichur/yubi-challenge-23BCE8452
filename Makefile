PYTHON ?= $(shell command -v python3 || command -v python)

.PHONY: run test docker-run lint clean

run:
	PYTHONPATH=src $(PYTHON) -m apms.main --accounts 50 --days 504 --seed 42 --output-dir artifacts/

test:
	PYTHONPATH=src $(PYTHON) -m pytest -v

docker-run:
	docker build -t apms-sim . && docker run --rm apms-sim

lint:
	ruff check src tests

clean:
	rm -rf artifacts/ .pytest_cache/ build/ dist/ *.egg-info
