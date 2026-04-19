.PHONY: install smoke run backtest cuda-benchmark merge-cuda test clean

VENV_PYTHON := '/Volumes/Crucial X9/alpha_engine/.venv/bin/python'
CONFIG ?= /Volumes/Crucial X9/projects/p5_gpu_mc_exotics/configs/p5_config.yaml
SMOKE_CONFIG ?= /Volumes/Crucial X9/projects/p5_gpu_mc_exotics/configs/p5_smoke.yaml
CUDA_CONFIG ?= /Volumes/Crucial X9/projects/p5_gpu_mc_exotics/configs/p5_cuda.yaml
CUDA_DIR ?=

install:
	$(VENV_PYTHON) -m pip install -e .[dev]

smoke:
	PYTHONPATH=src $(VENV_PYTHON) -m p5.benchmark smoke --config "$(SMOKE_CONFIG)"

run:
	PYTHONPATH=src $(VENV_PYTHON) -m p5.benchmark run --config "$(CONFIG)"

backtest: run

cuda-benchmark:
	PYTHONPATH=src $(VENV_PYTHON) -m p5.benchmark cuda-benchmark --config "$(CUDA_CONFIG)"

merge-cuda:
	PYTHONPATH=src $(VENV_PYTHON) -m p5.benchmark merge-cuda --config "$(CONFIG)" $(if $(CUDA_DIR),--cuda-dir "$(CUDA_DIR)",)

test:
	PYTHONPATH=src $(VENV_PYTHON) -m pytest tests/ -v --cov=src/p5 --cov-report=term-missing

clean:
	rm -rf __pycache__ .pytest_cache htmlcov .coverage results/
