PYTHON ?= python3
export PYTHONPATH := $(CURDIR)/src
export OMP_NUM_THREADS := 1
export MPLBACKEND := Agg
export SOURCE_DATE_EPOCH := 1797980400

STAGES := train volgan finetune evaluate
VOLDIFF := $(PYTHON) -m voldiff

.PHONY: test fast full figures calibrate report slides supplement

test:
	$(PYTHON) -m pytest

fast:
	for s in $(STAGES); do $(VOLDIFF) $$s --small || exit 1; done
	$(VOLDIFF) figures --small

full:
	for k in 0 1 2; do for s in $(STAGES); do $(VOLDIFF) $$s --seed $$k || exit 1; done; done
	$(VOLDIFF) figures

figures:
	$(VOLDIFF) figures

calibrate:
	$(VOLDIFF) calibrate

report:
	cd report && tectonic main.tex

slides:
	cd slides && tectonic main.tex

supplement:
	cd report && tectonic supplement.tex
