#!/usr/bin/env bash
# Evaluate one checkpoint on the paper's benchmark suites with vLLM.
#
# Usage: DATA_ROOT=data bash scripts/eval.sh CHECKPOINT OUT_DIR [suite ...]
# Suites: deduction deduction_cot deduction_mc folio_gpqa standard multihop
#         capability drop dissimilar similar bbh_nochat code_nochat ppl_nochat.
# Without suite arguments the suites of the main table run (deduction,
# folio_gpqa, standard, multihop). Suites ending in _nochat run without the
# chat template, all others with it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_ALLOW_CODE_EVAL=1
CKPT="$1"; OUT="$2"; shift 2
DATA_ROOT="$(cd "${DATA_ROOT:-data}" && pwd)"
PY="${PYTHON:-python}"

# The task files refer to local eval data through @DATA_ROOT@.
TASKS="$(mktemp -d)"
trap 'rm -rf "$TASKS"' EXIT
cp "$ROOT"/lm_eval_tasks/lead_into_gold/* "$TASKS/"
sed -i "s|@DATA_ROOT@|$DATA_ROOT|g" "$TASKS"/*.yaml

suites=("$@")
[ ${#suites[@]} -eq 0 ] && suites=(deduction folio_gpqa standard multihop)
for s in "${suites[@]}"; do
  args=(--max_model_len 8192 --gmu 0.85)
  case "$s" in
    multihop) args=(--max_model_len 32768 --gmu 0.85) ;;
    ppl_nochat) args=(--max_model_len 8192 --gmu 0.6) ;;
  esac
  chat=(--apply-chat-template)
  [[ "$s" == *_nochat ]] && chat=()
  "$PY" "$ROOT/scripts/evaluate_lm_eval.py" \
    --checkpoint "$CKPT" --model vllm --suite "$s" --include-path "$TASKS" \
    --output-path "$OUT/$s" --batch-size auto --dtype bfloat16 \
    --gpu-memory-utilization "${args[3]}" --model-arg "max_model_len=${args[1]}" \
    --trust-remote-code --confirm-run-unsafe-code --log-samples "${chat[@]}"
done
