PDF = gwenedeg_bf16_panel_blis_avx2.pdf
TEX = gwenedeg_bf16_panel_blis_avx2.tex

.PHONY: all clean

all: $(PDF)

figs/fig1_mixed_precision_wall.pdf figs/fig2_panel_l1_architecture.pdf figs/fig3_end_to_end_zen2.pdf: gen_figures.py
	python3 gen_figures.py

$(PDF): $(TEX) figs/fig1_mixed_precision_wall.pdf figs/fig2_panel_l1_architecture.pdf figs/fig3_end_to_end_zen2.pdf
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null

clean:
	rm -rf figs $(PDF) *.aux *.log *.out
