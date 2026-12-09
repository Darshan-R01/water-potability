DATA ?= data/water_potability.csv

.PHONY: install run test clean

install:
	pip install -r requirements-dev.txt

run:
	python src/pipeline.py --data $(DATA)

test:
	pytest -q

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
