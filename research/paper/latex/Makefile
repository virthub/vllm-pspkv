# Build: make          (two passes; bibliography is inline, no bibtex needed)
#        make clean    (remove aux files)
#        make open     (open the PDF)

# TinyTeX lives outside PATH on this machine; prepend it so `make` works
# from any shell. Harmless if pdflatex is already on PATH.
PATH := $(HOME)/.TinyTeX/bin/x86_64-linux:$(PATH)

PDF   = main.pdf
FLAGS = -interaction=nonstopmode -file-line-error

all: $(PDF)

$(PDF): main.tex figures/system_architecture.pdf figures/page_lifecycle.pdf
	pdflatex $(FLAGS) main.tex
	pdflatex $(FLAGS) main.tex

open: $(PDF)
	xdg-open $(PDF) 2>/dev/null || true

clean:
	rm -f main.aux main.log main.out main.toc main.synctex.gz

distclean: clean
	rm -f $(PDF)

.PHONY: all open clean distclean
