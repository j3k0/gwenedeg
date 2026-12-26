PDF = gwenedeg_sparse_attention_cpu.pdf
TEX = gwenedeg_sparse_attention_cpu.tex

.PHONY: all clean

all: $(PDF)

figs/fig1_page_layout.pdf figs/fig2_qsa_scaling.pdf figs/fig3_radix_topk.pdf: gen_figures.py
	python3 gen_figures.py

$(PDF): $(TEX) figs/fig1_page_layout.pdf figs/fig2_qsa_scaling.pdf figs/fig3_radix_topk.pdf
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null

clean:
	rm -rf figs $(PDF) *.aux *.log *.out
