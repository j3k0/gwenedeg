PDF = gwenedeg_avx2_deferred_widening.pdf
TEX = gwenedeg_avx2_deferred_widening.tex

.PHONY: all clean

all: $(PDF)

figs/fig1_overflow_horizon.pdf figs/fig2_avx2_ablation.pdf figs/fig3_pareto_quality.pdf: gen_figures.py
	python3 gen_figures.py

$(PDF): $(TEX) figs/fig1_overflow_horizon.pdf figs/fig2_avx2_ablation.pdf figs/fig3_pareto_quality.pdf
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null

clean:
	rm -rf figs $(PDF) *.aux *.log *.out
