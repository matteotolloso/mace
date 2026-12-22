#!/usr/bin/env bash
# Build the arXiv source bundle of a manuscript in the arXiv layout (see README.md here).
# Usage: [TEXLIVE_BIN=<dir with latexmk, latexpand>] papers/arxiv/make_arxiv.sh <manuscript folder>
# Output: arxiv-build/src/ (main.tex flattened and comment-free, main.bbl, used figures),
#         arxiv-build/arxiv.tar.gz (upload this) and arxiv-build/check.pdf (bundle compiled
#         alone with pdfLaTeX and no BibTeX, as arXiv does).
set -euo pipefail
cd "${1:?usage: make_arxiv.sh <manuscript folder>}"
export PATH=${TEXLIVE_BIN:+$TEXLIVE_BIN:}$PATH
MAIN=iclr2027_conference
OUT=arxiv-build
SRC=$OUT/src

latexmk -pdf -interaction=nonstopmode -quiet $MAIN.tex >/dev/null
rm -rf "$OUT"; mkdir -p "$SRC/figures"

# Inline math_commands.tex and drop every comment (arXiv publishes the source); then drop
# the lines left with a bare "%" (a comment-only line produces no output, so this is safe)
# and the empty "%" left after a space at line ends (the space already ends the word)
# and use neutral file names (main.tex/main.bbl, \bibliography{references}).
latexpand --empty-comments $MAIN.tex \
  | grep -v '^[[:space:]]*%[[:space:]]*$' \
  | sed -E 's/[[:space:]]+%$//' \
  | sed 's/\\bibliography{iclr2027_conference}/\\bibliography{references}/' > "$SRC/main.tex"
cp $MAIN.bbl "$SRC/main.bbl"   # standard packages only (article, authblk, tgtermes, natbib...)

# Copy only the figures that the flattened source includes.
grep -o '\\includegraphics\(\[[^]]*\]\)\?{[^}]*}' "$SRC/main.tex" \
  | sed 's/.*{\(.*\)}/\1/' | sort -u | while read -r f; do cp "$f" "$SRC/$f"; done

# Compile the bundle alone (no BibTeX) to check that it is self-contained.
CHK=$(mktemp -d); cp -r "$SRC"/. "$CHK"/
( cd "$CHK" && pdflatex -interaction=nonstopmode main.tex >/dev/null \
             && pdflatex -interaction=nonstopmode main.tex >/dev/null )
grep -E "undefined|Output written" "$CHK/main.log" || true
cp "$CHK/main.pdf" "$OUT/check.pdf"; rm -rf "$CHK"

# Privacy audit: comments, TODOs, local paths and user names in the sources and in the
# figure PDFs (raw bytes, including metadata). Any hit is printed; the bundle is still built.
echo "--- audit"
grep -n '\(^\|[^\\]\)%' "$SRC/main.tex" | sed 's/^/comment marker: /' | head || true
grep -n -i -E 'todo|fixme|iclr|new_figures|results\.md|anonymous|\\iffalse|begin\{comment\}' \
  "$SRC/main.tex" "$SRC/main.bbl" | sed 's/^/keyword: /' || true
for f in "$SRC"/figures/*.pdf; do
  LC_ALL=C grep -a -o -i -E '/raid/[^ )>]*|/home/[^ )>]*|/Users/[^ )>]*|C:\\\\Users[^ )>]*|m\.tolloso|tolloso|/Author ?\([^)]*\)' "$f" \
    | sort -u | sed "s|^|$(basename "$f"): |" || true
done
echo "--- end audit"

tar -czf "$OUT/arxiv.tar.gz" --owner=0 --group=0 --numeric-owner -C "$SRC" main.tex main.bbl figures
echo "bundle: $OUT/arxiv.tar.gz ($(du -h "$OUT/arxiv.tar.gz" | cut -f1)), $(ls "$SRC/figures" | wc -l) figures"
