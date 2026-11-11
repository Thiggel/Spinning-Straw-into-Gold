#!/usr/bin/env bash
# Full-parameter SFT of Qwen2.5-7B on one prepared mixture, as in the paper.
#
# Usage: bash scripts/train.sh MIXTURE_DIR RUN_NAME [extra train_sft.py args]
# Extra arguments override the defaults below, for example --seed 3408 or
# --train-samples 25000 for the size ablation.
# Runs on 4 GPUs with FSDP. The effective batch size is 4 x 2 x 16 = 128
# sequences. Set NPROC to change the GPU count and adjust --grad-accum so
# that NPROC x 2 x grad_accum stays 128.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
MIX="$1"; RUN="$2"; shift 2
NPROC="${NPROC:-4}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B}"
# Qwen2DecoderLayer for Qwen2.5, LlamaDecoderLayer for Llama-3.1, Olmo2DecoderLayer for OLMo-2.
LAYER="${LAYER:-Qwen2DecoderLayer}"

torchrun --nproc_per_node "$NPROC" "$ROOT/scripts/train_sft.py" \
  --model "$MODEL" --prepared-dataset "$MIX" --run-name "$RUN" \
  --output-dir "${OUT_ROOT:-runs}/$RUN" \
  --train-split train --eval-split eval \
  --train-samples 100000 --eval-samples 2048 \
  --max-length 8192 --max-truncated-frac 0.005 \
  --num-train-epochs 1 --max-steps -1 \
  --lr 5e-6 --warmup-steps 0 --warmup-ratio 0.03 \
  --per-device-batch-size 2 --per-device-eval-batch-size 1 --grad-accum 16 \
  --eval-steps 2000 --save-steps 200 --save-total-limit 1 \
  --format-mode chat --single-turn-only --no-wrap-answer-tags \
  --full-parameter --fsdp "full_shard auto_wrap" \
  --fsdp-transformer-layer-cls-to-wrap "$LAYER" \
  --gradient-checkpointing --bf16 --report-to none \
  --resume-from-checkpoint auto "$@"
