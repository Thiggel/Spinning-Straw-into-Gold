# Spinning Straw into Gold: Small Amounts of Synthetic Derivations Improve Reasoning in Instruction-Tuned Models

Code for the paper "Spinning Straw into Gold: Small Amounts of Synthetic Derivations Improve Reasoning in Instruction-Tuned Models" (ICLR 2027).

- Training mixtures: [SpinningStrawIntoGold-SFT-Mixtures](https://huggingface.co/datasets/flaitenberger/SpinningStrawIntoGold-SFT-Mixtures)
- Datasets and fine-tuned checkpoints: [Hugging Face collection](https://huggingface.co/collections/flaitenberger/spinning-straw-into-gold-6b05f61d73d00487840ef9a6)

The code generates multi-hop deduction problems
with checked proofs (BranchProof), renders each proof either as a formal
derivation or as English sentences, replaces a share of an instruction-tuning
mixture with these derivations, fine-tunes a base model on the result and
evaluates it with lm-evaluation-harness.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

The paper used Python 3.12, CUDA 12.8 and nodes with 4 H100 or A100 80GB
GPUs. vLLM and the training stack can live in separate environments if their
torch builds conflict.

GPQA-Diamond and the Dolci and Tulu corpora are downloaded from the Hugging
Face Hub. ProofWriter has to be downloaded by hand from AllenAI:

```bash
mkdir -p data/raw && cd data/raw
wget https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip
unzip proofwriter-dataset-V2020.12.3.zip
```

## Layout

- `synthetic_dataset.py`, `synthrlvl/` and `logic_engine/` generate BranchProof
  problems, render them in the two notations and check derivations.
- `scripts/data/` builds the instruction mixtures and the evaluation files.
- `scripts/controls/` builds the matched controls (answer only, shuffled
  lines, procedural traces, reasoning traces from Dolci).
- `scripts/train_sft.py` is the fine-tuning script, `scripts/train.sh` calls it
  with the paper's hyperparameters.
- `scripts/evaluate_lm_eval.py` runs lm-evaluation-harness on a named suite,
  `scripts/eval.sh` runs a list of suites for one checkpoint.
- `lm_eval_tasks/lead_into_gold/` holds the task definitions for ProofWriter by
  depth, BranchProof, FOLIO, GPQA-Diamond and the LongBench multi-hop sets.
- `scripts/analysis/general_ci.py` computes the paired bootstrap intervals of
  the general-benchmark table.

## Data

```bash
DATA_ROOT=data bash scripts/regenerate_data.sh
```

This rebuilds the mixtures listed below and the local evaluation files, with
the seeds of the paper. The main mixtures and the content ablations can also be
downloaded from the [dataset on Hugging Face](https://huggingface.co/datasets/flaitenberger/SpinningStrawIntoGold-SFT-Mixtures). Single steps can be run by name, for
example `bash scripts/regenerate_data.sh dolci branchproof dose`. The steps
are

| step | output in `$DATA_ROOT` | used in |
|---|---|---|
| `dolci` | `dolci/dolci_100k`, `dolci/dolci_200k` | all mixtures |
| `branchproof` | `branchproof/train_fixedtarget_up_to_{5,10,15,20,25}_50k` | all derivations |
| `dose` | `mixtures/control_p00`, `mixtures/{logic,nl_exact}_p{01,05,10,25}` | main results, general benchmarks, multi-hop, FOLIO, BIG-Bench Hard |
| `size` | `mixtures/{control,nl_exact_p05,nl_exact_p10}_n{025,050,200}k` | mixture size |
| `depth` | `mixtures/{logic,nl_exact}_band{5,15}_p10` | training depth |
| `mixed` | `mixtures/mixed_{plain,cond}_p{02,05,10,20}` | both notations in one mixture |
| `conditioned` | `mixtures/mode_conditioned_p10` | notation named in the prompt |
| `alone` | `mixtures/{logic,nl_exact}_only` | derivations without instruction data |
| `tulu` | `tulu/tulu_100k`, `mixtures/tulu_{control_p00,logic_p05}` | second instruction corpus |
| `controls` | `mixtures/controls/{answer_only,shuffled,procedural,dolci_reasoning}_{logic_p25,nl_exact_p10}` | matched controls |
| `eval` | `eval/graded_deduction`, `eval/folio`, `eval/gpqa_diamond` | evaluation |

The `formal` rendering of the paper is called `logic` in the code and the
`English` rendering `nl_exact`. Each mixture directory is a Hugging Face
`DatasetDict` with `train` and `eval` splits and a manifest of its build
arguments.

## Training

```bash
bash scripts/train.sh data/mixtures/logic_p25 logic_p25_seed3407 --seed 3407
```

This trains Qwen2.5-7B on 4 GPUs for one epoch with a global batch of 128
sequences, learning rate 5e-6, warmup ratio 0.03 and a maximum length of
8192 tokens. The run stops before training if more than 0.5 percent of the
targets would be truncated. Further arguments are passed to
`scripts/train_sft.py` and override the defaults, for example
`--train-samples 25000` for the size ablation. Other base models are set with
`MODEL` and their decoder layer class with `LAYER`:

```bash
MODEL=meta-llama/Llama-3.1-8B LAYER=LlamaDecoderLayer \
  bash scripts/train.sh data/mixtures/logic_p05 llama_logic_p05_seed3407
```

Qwen2.5-32B uses the same configuration on 8 GPUs (`NPROC=8`, with
`--grad-accum 8` to keep the batch at 128). The final model is written to
`runs/<run name>/final`.

## Evaluation

```bash
DATA_ROOT=data bash scripts/eval.sh runs/logic_p25_seed3407/final \
  results/logic_p25_seed3407 deduction folio_gpqa standard multihop
```

Each suite is written to `results/<run name>/<suite>/` with per-item sample
logs. The suites and the tables they feed are

| suite | tasks | tables |
|---|---|---|
| `deduction` | ProofWriter depth 0 to 5 | main results, depth, size, controls, model family |
| `deduction_cot`, `deduction_mc` | ProofWriter with a reasoning prompt, and as multiple choice | answer format appendix |
| `folio_gpqa` | FOLIO validation, GPQA-Diamond | main results, FOLIO by label |
| `standard` | GSM8K, BIG-Bench Hard, MMLU, ARC-Challenge, LogiQA, HellaSwag, WinoGrande, PIQA | general benchmarks |
| `bbh_nochat` | BIG-Bench Hard without the chat template | BIG-Bench Hard by subtask, web of lies |
| `code_nochat` | HumanEval, MBPP | general benchmarks |
| `multihop` | HotpotQA, 2WikiMQA, MuSiQue from LongBench | multi-hop |
| `capability`, `drop`, `dissimilar`, `similar`, `ppl_nochat` | instruction following, reading comprehension, further reasoning and knowledge benchmarks | controls appendix |

The multi-hop suite runs with a context of 32768 tokens, all others with 8192.
HumanEval and MBPP execute generated code, so run them in a sandbox.

The paired bootstrap intervals for the general benchmarks are computed from
the sample logs with

```bash
python scripts/analysis/general_ci.py results general_ci.csv
```

which expects run directories named `<mixture>_seed<N>` as above.

## Not included

`scripts/regenerate_data.sh` does not build the 30, 40 and 50 percent shares,
the SmolTalk, OpenHermes-2.5 and FLD mixtures, or the mixtures that keep the
code rows or add the derivations to the full baseline. The FLD mixture and the
last two are in the Hugging Face dataset. The midtraining experiment of the appendix was run with a separate pretraining
codebase, and the OLMo-3-7B crossover experiment with LoRA adapters on paired
problems was run with separate scripts. Neither is part of this repository.
The per-table aggregation of the sample logs into the LaTeX tables is also not
included.

## License

MIT, see `LICENSE`.
