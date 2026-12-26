PAPER = gwenedeg_zero_copy_ssm_rollback
FIGS  = figs/fig1_rollback_protocol.pdf figs/fig2_rollback_ablations.pdf figs/fig3_deltanet_and_mtp.pdf

.PHONY: all figs clean

all: $(PAPER).pdf

figs: $(FIGS)

$(FIGS): gen_figures.py
	python3 gen_figures.py

$(PAPER).pdf: $(PAPER).tex $(FIGS)
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex

clean:
	rm -rf figs $(PAPER).aux $(PAPER).log $(PAPER).out $(PAPER).pdf
