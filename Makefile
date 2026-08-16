.PHONY: install test verify strict-check lint format-check example checksums package

install:
	python -m pip install -e ".[dev,nifti]"

test:
	pytest -q

verify:
	python scripts/verify_repository.py

strict-check:
	python scripts/verify_repository.py --strict

lint:
	ruff check src tests scripts examples

format-check:
	ruff format --check src tests scripts examples

example:
	python examples/decode_numpy.py
	python examples/synthetic_train_step.py

checksums:
	python scripts/generate_sha256s.py . --output SHA256SUMS

package:
	python -m build
