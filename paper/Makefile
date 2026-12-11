.PHONY: pdf figures clean

figures:
	python ../figures/generate_paper_figures.py --out-dir ../figures/out

pdf:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc main.pdf
