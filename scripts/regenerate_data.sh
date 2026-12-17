#!/usr/bin/env bash
# Rebuild the training mixtures of the main comparison and the content ablations,
# and the evaluation splits.
#
# Usage: DATA_ROOT=data bash scripts/regenerate_data.sh [step ...]
# Steps: dolci branchproof dose size depth mixed conditioned alone tulu
#        controls eval. Without arguments all steps run in this order.
#
# All seeds are fixed. The ProofWriter raw data must be downloaded first, see
# README.md. Mixtures are written to $DATA_ROOT/mixtures/<name>.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
DATA_ROOT="${DATA_ROOT:-data}"
PY="${PYTHON:-python}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen2.5-7B}"
DOLCI100="$DATA_ROOT/dolci/dolci_100k"
DOLCI200="$DATA_ROOT/dolci/dolci_200k"
BP="$DATA_ROOT/branchproof"
MIX="$DATA_ROOT/mixtures"
MIX_SEED=20260912

step_dolci() {
  # Single-turn Dolci subsets, tokenized with the chat template and saved as
  # train/eval splits. The 200k subset supplies the 200k size arm and the
  # extra rows of the dolci_reasoning control.
  for n in 100000 200000; do
    "$PY" "$ROOT/scripts/train_sft.py" --dry-run \
      --model "$TOKENIZER" \
      --dataset allenai/Dolci-Instruct-SFT-No-Tools \
      --dataset-revision 9156a5a542b2503100d4f1fabbf50be5eb25d977 \
      --train-split train --eval-split train \
      --train-samples "$n" --eval-samples 2048 --seed 3407 \
      --single-turn-only --format-mode chat --no-wrap-answer-tags --max-length 4096 \
      --prepared-dataset-output "$DATA_ROOT/dolci/dolci_$((n / 1000))k"
  done
}

step_branchproof() {
  # BranchProof problems with proofs of up to 5, 10, 15, 20 and 25 steps,
  # 50k training rows per band.
  "$PY" -m synthrlvl.datasets.materialize \
    --output-root "$BP" \
    --train-up-to-3-rows 0 \
    --train-up-to-5-subset train_fixedtarget_up_to_5_50k --train-up-to-5-rows 50000 \
    --train-up-to-10-subset train_fixedtarget_up_to_10_50k --train-up-to-10-rows 50000 \
    --train-up-to-15-subset train_fixedtarget_up_to_15_50k --train-up-to-15-rows 50000 \
    --train-up-to-20-subset train_fixedtarget_up_to_20_50k --train-up-to-20-rows 50000 \
    --train-up-to-25-subset train_fixedtarget_up_to_25_50k --train-up-to-25-rows 50000 \
    --val-rows-per-step 1000 --val-max-step 50 \
    --seed 3407 --distractor-ratio 0.5 --difficulty hard_fsa_schema \
    --branching-factor 4 --train-shortcut-rate 0.0 --val-shortcut-rate 0.0 \
    --chunk-size 10000
}

mixture() {  # mixture <name> <dolci> <band> <template> <frac> <total> <seed>
  local tmp="$MIX/.tmp_$1"
  rm -rf "$tmp"
  "$PY" "$ROOT/scripts/data/build_reasoning_mixture_sft.py" --dolci "$2" --bp-root "$BP" \
    --out-root "$tmp" --band "$3" --template "$4" --frac "$5" --total "$6" --seed "$7"
  rm -rf "${MIX:?}/$1"
  mv "$tmp"/* "$MIX/$1"
  rm -rf "$tmp"
}

step_dose() {
  # Main result (Table 1) and dose sweep: formal (logic) and English (nl_exact)
  # derivations at 1, 5, 10 and 25 percent of 100k rows.
  mixture control_p00 "$DOLCI100" 25 logic 0.0 100000 $MIX_SEED
  for t in logic nl_exact; do
    for f in 0.01 0.05 0.10 0.25; do
      mixture "${t}_p$(printf '%02d' "$(echo "$f*100/1" | bc)")" "$DOLCI100" 25 "$t" "$f" 100000 $MIX_SEED
    done
  done
}

step_size() {
  # Mixture size: 25k, 50k and 200k rows, English derivations at 5 and 10
  # percent and the matching baselines.
  for n in 25000 50000 200000; do
    local d="$DOLCI100"; [ "$n" = 200000 ] && d="$DOLCI200"
    local s; s="n$(printf '%03d' $((n / 1000)))k"
    mixture "control_$s" "$d" 25 nl_exact 0.0 "$n" $MIX_SEED
    mixture "nl_exact_p05_$s" "$d" 25 nl_exact 0.05 "$n" $MIX_SEED
    mixture "nl_exact_p10_$s" "$d" 25 nl_exact 0.10 "$n" $MIX_SEED
  done
}

step_depth() {
  # Training depth: proofs of up to 5 and 15 steps at 10 percent.
  for b in 5 15; do
    for t in logic nl_exact; do
      mixture "${t}_band${b}_p10" "$DOLCI100" "$b" "$t" 0.10 100000 3407
    done
  done
}

step_mixed() {
  # Both notations in one mixture, with and without a notation instruction.
  "$PY" "$ROOT/scripts/data/build_mixed_notation_mixtures.py" --dolci "$DOLCI100" \
    --bp-root "$BP" --out-root "$MIX" --fracs 0.02 0.05 0.10 0.20 --seed 20260917
}

step_conditioned() {
  # 90k Dolci rows and 5k rows of each notation, taken from the 10 percent arms.
  "$PY" "$ROOT/scripts/data/build_mode_conditioned_mixture.py" \
    --formal-mixture "$MIX/logic_p10" --english-mixture "$MIX/nl_exact_p10" \
    --out "$MIX/mode_conditioned_p10"
}

step_alone() {
  for t in logic nl_exact; do
    "$PY" "$ROOT/scripts/data/build_derivations_only.py" --dolci "$DOLCI100" \
      --bp-root "$BP" --template "$t" --out "$MIX/${t}_only"
  done
}

step_tulu() {
  # Second instruction corpus (Tulu 3 SFT), baseline and 5 percent formal.
  "$PY" "$ROOT/scripts/data/build_second_corpus.py" --out "$DATA_ROOT/tulu/tulu_100k" \
    --tokenizer "$TOKENIZER"
  mixture tulu_control_p00 "$DATA_ROOT/tulu/tulu_100k" 25 logic 0.0 100000 $MIX_SEED
  mixture tulu_logic_p05 "$DATA_ROOT/tulu/tulu_100k" 25 logic 0.05 100000 $MIX_SEED
}

step_controls() {
  # Matched controls for the formal 25 percent and English 10 percent arms.
  for tf in "logic 0.25 logic_p25" "nl_exact 0.10 nl_exact_p10"; do
    set -- $tf
    "$PY" "$ROOT/scripts/controls/build_controls.py" --dolci "$DOLCI100" \
      --dolci-extra "$DOLCI200" --bp-root "$BP" --out-root "$MIX/controls" \
      --template "$1" --frac "$2" --verify-against "$MIX/$3"
    "$PY" "$ROOT/scripts/controls/fix_procedural_tokens.py" \
      --control "$MIX/controls/procedural_$3" --reference "$MIX/$3" \
      --template "$1" --tokenizer "$TOKENIZER" --out "$MIX/controls/procedural_$3.fixed"
    rm -rf "$MIX/controls/procedural_$3"
    mv "$MIX/controls/procedural_$3.fixed" "$MIX/controls/procedural_$3"
  done
}

step_eval() {
  "$PY" "$ROOT/scripts/data/build_graded_deduction_eval.py" \
    --pw-raw-root "$DATA_ROOT/raw/proofwriter-dataset-V2020.12.3" \
    --out-root "$DATA_ROOT/eval/graded_deduction" --tokenizer "$TOKENIZER"
  "$PY" "$ROOT/scripts/data/build_folio_eval.py" --out "$DATA_ROOT/eval/folio"
  "$PY" "$ROOT/scripts/data/build_gpqa_eval.py" --out "$DATA_ROOT/eval/gpqa_diamond"
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(dolci branchproof dose size depth mixed conditioned alone tulu controls eval)
mkdir -p "$MIX"
for s in "${steps[@]}"; do
  echo "== $s"
  "step_$s"
done
