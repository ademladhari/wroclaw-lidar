.DEFAULT_GOAL := check
PIXI ?= pixi
STAGES := lint typecheck test check download inspect prepare labels data baseline pack quality evaluate infer buildings osm compare web-data web reproduce
.PHONY: $(STAGES)
$(STAGES):
	$(PIXI) run --locked $@

.PHONY: train
GPU_PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,.venv/bin/python)
train: export PYTHONPATH = src
train:
	$(GPU_PYTHON) -m wroclaw_lidar.train $(ARGS)
