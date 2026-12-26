.DEFAULT_GOAL := check
PIXI ?= pixi
STAGES := lint typecheck test check download inspect prepare labels data baseline pack quality evaluate infer buildings osm compare web-data web reproduce
.PHONY: $(STAGES)
$(STAGES):
	$(PIXI) run --locked $@

.PHONY: train
train:
	$(PIXI) run --locked -e model train
