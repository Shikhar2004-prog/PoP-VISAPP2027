#!/bin/bash
# Waits for the 3B and 2B pipelines, runs PoP + extras for them, rebuilds figures/tables and the PDF.
cd /storage/shikhar/visapp_pop
P=/home/shikhar/miniconda3/envs/ml_env/bin/python
for M in qwen2b qwen3b; do
  until [ -f results/diag/$M.csv ]; do sleep 60; done
  $P code/10_pop.py $M > logs/pop_$M.log 2>&1
  $P code/12_pop_extra.py $M > logs/extra_$M.log 2>&1
  echo "POP_DONE $M"
done
$P code/09_figs.py > logs/figs.log 2>&1
$P code/13_tables.py > logs/tables.log 2>&1
cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex > ../logs/latex.log
echo FINAL_DONE
