.PHONY: install lint type test test-fast audit train eval dashboard frontier model-hedging real-data
install:
	pip install -r requirements.txt -r requirements-dev.txt hypothesis && pip install -e .
lint:
	ruff check src tests
type:
	mypy src
test:
	pytest tests/ -m "not slow" --ignore=tests/test_hpo.py --cov=src --cov-fail-under=85
test-fast:
	pytest tests/test_env_hardening.py tests/test_uncertainty.py tests/test_bs_properties.py -q
audit:
	pip-audit -r requirements.txt
train:
	python -m src.training.train --config configs/training.yaml
dashboard:
	streamlit run src/dashboard/app.py
frontier:
	python -m experiments.frontier --deep-lams 0.03 0.3 3 --deep-cvar \
		--ww-gammas 0.01 0.1 1 10 100 1000 --n-episodes 1000 \
		$(foreach s,$(SAC),--sac $(s)) --output results/frontier
model-hedging:
	python -m experiments.model_hedging --models heston merton --n-episodes 1000 \
		--output results/model_hedging
real-data:
	python -m experiments.real_data --output results/real_data
