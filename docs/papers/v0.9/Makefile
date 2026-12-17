PDF = gwenedeg_qwen4_cpu.pdf
TEX = gwenedeg_qwen4_cpu.tex

.PHONY: all clean

all: $(PDF)

figs/fig1_zen4_head2head.pdf: gen_figures.py
	python3 gen_figures.py

$(PDF): $(TEX) figs/fig1_zen4_head2head.pdf
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null
	pdflatex -interaction=nonstopmode $(TEX) >/dev/null

clean:
	rm -rf figs $(PDF) *.aux *.log *.out
