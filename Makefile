.PHONY: test smoke full
test:
	PYTHONPATH=src python -m pytest -q tests
smoke:
	STRIDE_PROFILE=smoke ./run_all.sh
full:
	STRIDE_PROFILE=full ./run_all.sh
