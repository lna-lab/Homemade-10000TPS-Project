#!/bin/bash
# MiniMax-M2.7 NVFP4 — TP=2 DP=2 (4 GPUs, 1.91x FP8 throughput)
# Peak: 3,995 tok/s @ c=128

TRINITY_TURBO_ENABLED=0 \
NCCL_P2P_DISABLE=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
python3 -m vllm.entrypoints.openai.api_server \
  --model lukealonso/MiniMax-M2.7-NVFP4 \
  --host 0.0.0.0 \
  --port 8040 \
  --served-model-name minimax-m27-nvfp4 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --disable-custom-all-reduce
