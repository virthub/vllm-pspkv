#!/bin/sh
# Build main.pdf with TinyTeX. Works without `make` (not installed here).
set -e
export PATH="$HOME/.TinyTeX/bin/x86_64-linux:$PATH"
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -file-line-error main.tex > build.log 2>&1 || {
  echo "build failed; first errors:"; grep -n -E "^\./main.tex:[0-9]+:|^!" build.log | head -10; exit 1; }
pdflatex -interaction=nonstopmode -file-line-error main.tex > build.log 2>&1 || {
  echo "second pass failed"; exit 1; }
echo "built $(pwd)/main.pdf"
