.DEFAULT_GOAL := check
PIXI ?= pixi
STAGES := lint typecheck test check download inspect prepare labels data baseline train evaluate infer buildings osm compare web-data web reproduce
.PHONY: $(STAGES)
$(STAGES):
	$(PIXI) run --locked $@
