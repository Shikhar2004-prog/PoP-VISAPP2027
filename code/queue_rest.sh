#!/bin/bash
# After the 7B pipeline: 3B generation (GPUs 2,3) -> 3B pipeline -> 2B pipeline (2B gen runs on GPU 7 meanwhile)
cd /storage/shikhar/visapp_pop
P=/home/shikhar/miniconda3/envs/ml_env/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q PIPELINE_DONE logs/pipe7b.log 2>/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=2 $P code/02_generate.py qwen3b 0 2 > logs/gen3b_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $P code/02_generate.py qwen3b 1 2 > logs/gen3b_1.log 2>&1 &
wait
bash code/run_model.sh qwen3b 2 3 > logs/pipe3b.log 2>&1
until grep -q "^done" logs/gen2b.log; do sleep 30; done
bash code/run_model.sh qwen2b 2 3 > logs/pipe2b.log 2>&1
echo QUEUE_DONE
