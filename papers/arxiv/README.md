# arXiv preprint

arXiv:2610.35560. Source: https://github.com/matteotolloso/UQ-MF-Arxiv- (`f342f6b`, 2026-10-27; the local
clone was removed on 2026-12-22). It is the ICLR 2027 submission, de-anonymized, **without** the
additional baselines and ablations that `manuscript/` gained on 2026-11-10, so `manuscript/` is the
version to build on.

`make_arxiv.sh <manuscript folder>` builds the upload bundle (flattened, comment-free source, `.bbl`,
used figures only, test compilation, privacy audit). For a new arXiv version, repeat the layout changes
made in that repository:

- plain `article` (11pt, 1in margins, TeX Gyre Termes, `natbib` round + `plainnat`, `authblk`) instead of the
  ICLR template, whose `\flushbottom` left large gaps under figures;
- author names, affiliations and emails; no running header; unused macros (`\luigi`, `\revise`, `\fix`, `\new`) dropped;
- code link https://github.com/matteotolloso/mace; "the anonymous repository" -> "the repository".
