PDF = gwenedeg_q3t_dual_lut_moe.pdf
TEX = gwenedeg_q3t_dual_lut_moe.tex

.PHONY: all clean

all: $(PDF)

figs/fig1_q3t_datapath.pdf figs/fig2_microbench_q3t_vs_q4t.pdf figs/fig3_quality_and_e2e.pdf: gen_figures.py
	python3 gen_figures.py

$(PDF): $(TEX) figs/fig1_q3t_datapath.pdf figs/fig2_microbench_q3t_vs_q4t.pdf figs/fig3_quality_and_e2e.pdf
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null

clean:
	rm -rf figs $(PDF) *.aux *.log *.out
