#!/bin/bash
# Compile LaTeX paper

echo "Compiling LaTeX paper..."
pdflatex hnn_lnn_finance_paper.tex
bibtex hnn_lnn_finance_paper
pdflatex hnn_lnn_finance_paper.tex
pdflatex hnn_lnn_finance_paper.tex

echo "Cleaning up auxiliary files..."
rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fls *.fdb_latexmk

echo "Paper compiled successfully!"
if [ -f "hnn_lnn_finance_paper.pdf" ]; then
    echo "PDF generated: hnn_lnn_finance_paper.pdf"
fi
