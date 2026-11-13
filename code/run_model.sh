#!/bin/bash
# Full pipeline for one model after its generation shards finished.
# Usage: bash run_model.sh MODEL GPU_A GPU_B
set -e
M=$1; GA=$2; GB=$3
cd /storage/shikhar/visapp_pop
if [ -f results/diag/$M.csv ] && [ "$FORCE" != 1 ]; then echo "skip $M (results exist)"; echo PIPELINE_DONE $M; exit 0; fi
P=/home/shikhar/miniconda3/envs/ml_env/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P code/03_candidates.py $M 2>&1 | tee logs/cands_$M.log
CUDA_VISIBLE_DEVICES=$GA $P code/04_score.py $M img 0 2 > logs/score_${M}_0.log 2>&1 &
PA=$!
CUDA_VISIBLE_DEVICES=$GB $P code/04_score.py $M img 1 2 > logs/score_${M}_1.log 2>&1 &
PB=$!
wait $PA
CUDA_VISIBLE_DEVICES=$GA $P code/04_score.py $M fixed > logs/score_${M}_fixed.log 2>&1 &
PF=$!
wait $PB
CUDA_VISIBLE_DEVICES=$GB $P code/06_probe.py read $M > logs/probe_$M.log 2>&1 || true
CUDA_VISIBLE_DEVICES=$GB $P code/06_probe.py score $M > logs/probescore_$M.log 2>&1 || true
wait $PF
$P code/05_rerank.py $M 2>&1 | tee logs/rerank_$M.log
$P code/07_diag.py $M 2>&1 | tee logs/diag_$M.log
echo PIPELINE_DONE $M
