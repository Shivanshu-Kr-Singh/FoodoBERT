#!/bin/sh
# Full build: tectonic runs TeX, BibTeX and reruns until references settle.
set -e
cd "$(dirname "$0")"
tectonic -X compile main.tex
mv -f main.pdf FoodoBERT_BTP_Report.pdf
echo "Built $(pwd)/FoodoBERT_BTP_Report.pdf"
