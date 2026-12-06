.PHONY: setup test lint fmt licenses licenses-dev smoke check docker-build docker-smoke docker-licenses

IMAGE ?= probably-wrong

setup:            ## create .venv with runtime, dev and energy dependencies
	uv sync --extra energy

test:             ## unit tests
	uv run pytest

lint:             ## ruff lint + format check
	uv run ruff check src tests
	uv run ruff format --check src tests

fmt:              ## auto-format
	uv run ruff format src tests
	uv run ruff check --fix src tests

licenses:         ## OSI licence audit of what ships in the image (rule R7) -> licenses/REPORT.md
	uv run python -m pw licenses --out licenses/REPORT.md --strict

licenses-dev:     ## same audit including the dev-only energy extra (not shipped)
	uv run python -m pw licenses --extra energy --strict

smoke:            ## end-to-end harness check on synthetic data (temp dir, not logged)
	uv run python -m pw smoke

check: lint test licenses smoke   ## everything that must pass before a commit

docker-build:
	docker build -t $(IMAGE) .

docker-smoke: docker-build
	docker run --rm $(IMAGE) smoke

docker-licenses: docker-build   ## audit exactly what ships in the image
	docker run --rm $(IMAGE) licenses --scope all --strict
