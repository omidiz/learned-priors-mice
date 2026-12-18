#!/usr/bin/env bash
# Build the Science Advances submission files in this folder:
#   main.pdf             manuscript (numbered references; figures after the Materials and Methods)
#   supplement.pdf       Supplementary Materials (cites the main reference list by number)
#   combined_review.pdf  manuscript + Supplementary Materials, for the initial evaluation
#   cover_letter.pdf     cover letter
set -euo pipefail
cd "$(dirname "$0")"

latex() { pdflatex -interaction=nonstopmode -halt-on-error "$1" > "build_$1.log"; }

latex main
bibtex main > /dev/null
latex main
latex main

# reference numbers of the main text, for citations in the Supplementary Materials
python3 - <<'EOF'
import re
aux = open("main.aux").read()
out = []
for key, num in re.findall(r"\\bibcite\{([^}]*)\}\{\{(\d+)\}", aux):
    out.append(r"\expandafter\def\csname mainref@%s\endcsname{%s}" % (key, num))
open("refnums.tex", "w").write("\n".join(out) + "\n")
EOF

latex supplement
latex supplement
latex cover_letter

# pypdf keeps the internal links of both files (pdfunite drops the supplement's destinations)
python3 - <<'PY'
import logging
from pypdf import PdfWriter
logging.getLogger("pypdf").setLevel(logging.ERROR)
w = PdfWriter()
w.append("main.pdf")
w.append("supplement.pdf")
w.write("combined_review.pdf")
w.close()
PY

for f in main supplement cover_letter; do
  if grep -q "^!" "build_$f.log" || grep -q "undefined" "build_$f.log"; then
    echo "problems in $f (see build_$f.log)"; exit 1
  fi
done
echo "built: main.pdf supplement.pdf combined_review.pdf cover_letter.pdf"
