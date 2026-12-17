from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any


_ANSWER_RE = re.compile(r"<answer>\s*(.*?)(?:\s*</answer>|$)", re.IGNORECASE | re.DOTALL)
_NUMBER_RE = re.compile(r"-?\$?[0-9][0-9,]*(?:\.[0-9]+)?")
_LONGBENCH_PREFIX_RE = re.compile(
    r"^\s*Answer the question based on the given passages\.\s*"
    r"Only give me the answer and do not output any other words\.\s*"
    r"The following are given passages\.\s*",
    re.IGNORECASE,
)
_LONGBENCH_SUFFIX_RE = re.compile(
    r"\s*Answer the question based on the given passages\.\s*"
    r"Only give me the answer and do not output any other words\.\s*$",
    re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(r"^(?:\s*Question:\s*)+", re.IGNORECASE)


def extract_answer(response: Any, *, allow_raw_fallback: bool = True) -> str:
    text = "" if response is None else str(response)
    matches = _ANSWER_RE.findall(text)
    if matches:
        return _clean_extracted(matches[-1])
    for marker in ("Final answer:", "final answer:", "Answer:", "answer:"):
        if marker in text:
            return _clean_extracted(text.rsplit(marker, 1)[-1])
    if not allow_raw_fallback:
        return ""
    return _clean_extracted(text)


def _clean_extracted(text: str) -> str:
    text = re.sub(r"</?(?:think|formal|natural|proof|conclusion|answer)[^>]*>", " ", str(text), flags=re.IGNORECASE)
    return " ".join(text.strip().split())


def _question_block(body: str) -> str:
    return f"<question>\n{str(body).strip()}\n</question>\n"


def _clean_longbench_context(context: Any) -> str:
    text = "" if context is None else str(context)
    text = _LONGBENCH_PREFIX_RE.sub("", text)
    return _LONGBENCH_SUFFIX_RE.sub("", text).strip()


def _clean_longbench_question(question: Any) -> str:
    text = "" if question is None else str(question)
    return _QUESTION_PREFIX_RE.sub("", text).strip()


def doc_to_text_longbench_tagged(doc: dict) -> str:
    return _question_block(
        "Answer the question using the given passages. Put only the final answer in <answer>...</answer>.\n\n"
        f"Passages:\n{_clean_longbench_context(doc.get('context', ''))}\n\n"
        f"Question: {_clean_longbench_question(doc.get('question', ''))}"
    )


def doc_to_text_longbench_standard(doc: dict) -> str:
    passages = _clean_longbench_context(doc.get("context", ""))
    question = _clean_longbench_question(doc.get("question", ""))
    return (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        f"The following are given passages.\n{passages}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        f"Question: {question}\nAnswer:"
    )


def doc_to_text_gsm8k_cot_bare(doc: dict) -> str:
    return _question_block(f"Question: {doc['question']}")


def doc_to_text_gsm8k_cot_prompted(doc: dict) -> str:
    return _question_block(
        f"Question: {doc['question']}\n"
        "Reason through the problem in your learned format, then put the final answer in <answer>...</answer>."
    )


def doc_to_text_longbench_cot_bare(doc: dict) -> str:
    return _question_block(
        f"Passages:\n{_clean_longbench_context(doc.get('context', ''))}\n\n"
        f"Question: {_clean_longbench_question(doc.get('question', ''))}"
    )


def doc_to_text_longbench_cot_prompted(doc: dict) -> str:
    return _question_block(
        f"Passages:\n{_clean_longbench_context(doc.get('context', ''))}\n\n"
        f"Question: {_clean_longbench_question(doc.get('question', ''))}\n"
        "Reason through the problem in your learned format, then put the final answer in <answer>...</answer>."
    )


def _gold_gsm8k_answer(doc: dict) -> str:
    answer = str(doc["answer"])
    if "####" in answer:
        return answer.rsplit("####", 1)[-1].strip()
    return answer.strip()


def _last_number(text: str) -> str:
    matches = _NUMBER_RE.findall(str(text))
    if not matches:
        return ""
    return _canonical_number(matches[-1])


def _canonical_number(text: str) -> str:
    value = str(text).strip().replace("$", "").replace(",", "")
    if re.fullmatch(r"-?[0-9]+\.0+", value):
        value = value.split(".", 1)[0]
    return value


def process_gsm8k_tagged(doc: dict, results: list[str]) -> dict[str, float]:
    raw = results[0] if results else ""
    extracted = extract_answer(raw, allow_raw_fallback=False)
    tag_found = bool(_ANSWER_RE.search(str(raw)))
    # Score only explicit answer content. Falling back to arbitrary raw numbers
    # in a formal trace can mark <answer>z</answer> correct when the gold number
    # appeared in premises.
    pred = _last_number(extracted) or extracted.strip()
    gold = _canonical_number(_gold_gsm8k_answer(doc))
    return {
        "exact_match": float(pred == gold),
        "tag_found": float(tag_found),
        "extracted_nonempty": float(bool(extracted.strip())),
    }


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(str(text).lower())))


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / max(1, len(pred_tokens))
    recall = same / max(1, len(gold_tokens))
    return (2 * precision * recall) / (precision + recall)


def qa_exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def process_longbench_qa_tagged(doc: dict, results: list[str]) -> dict[str, float]:
    raw = results[0] if results else ""
    extracted = extract_answer(raw, allow_raw_fallback=False)
    best_f1 = 0.0
    best_em = 0.0
    for answer in doc["answers"]:
        best_f1 = max(best_f1, qa_f1_score(extracted, str(answer)))
        best_em = max(best_em, qa_exact_match(extracted, str(answer)))
    return {
        "score": float(best_f1),
        "qa_f1_score": float(best_f1),
        "exact_match": float(best_em),
        "qa_exact_match": float(best_em),
        "tag_found": float(bool(_ANSWER_RE.search(str(raw)))),
        "extracted_nonempty": float(bool(extracted.strip())),
    }


def process_longbench_qa_standard(doc: dict, results: list[str]) -> dict[str, float]:
    """Match lm-eval's stock English LongBench QA-F1 scoring."""
    prediction = str(results[0]).strip() if results else ""
    best_f1 = max(
        (qa_f1_score(prediction, str(answer)) for answer in doc["answers"]),
        default=0.0,
    )
    return {"score": float(best_f1), "qa_f1_score": float(best_f1)}


# Graded deduction: ProofWriter (open-world) and deep BranchProof

_TFU_RE = re.compile(r"\b(true|false|unknown)\b", re.IGNORECASE)


def doc_to_text_deduction_pw(doc: dict) -> str:
    return (
        f"{str(doc['context']).strip()}\n\n"
        f"Question: {str(doc['question']).strip()}\n"
        "Based only on the statements above, is the claim true, false, or unknown? "
        "Answer with exactly one word: True, False, or Unknown.\n"
        "Answer:"
    )


def process_deduction_pw(doc: dict, results: list[str]) -> dict[str, float]:
    raw = str(results[0]) if results else ""
    match = _TFU_RE.search(raw)
    pred = match.group(1).lower() if match else ""
    gold = str(doc["answer"]).strip().lower()
    return {
        "exact_match": float(bool(pred) and pred == gold),
        "extracted_nonempty": float(bool(pred)),
    }


def doc_to_text_deduction_bp(doc: dict) -> str:
    return (
        f"{str(doc['context']).strip()}\n\n"
        f"Question: {str(doc['question']).strip()}\n"
        "Give only the final answer.\n"
        "Answer:"
    )


def process_deduction_bp(doc: dict, results: list[str]) -> dict[str, float]:
    raw = str(results[0]) if results else ""
    first_line = raw.strip().split("\n", 1)[0]
    pred = normalize_answer(first_line)
    gold = normalize_answer(str(doc["answer"]))
    return {
        "exact_match": float(bool(pred) and pred == gold),
        "extracted_nonempty": float(bool(pred)),
    }


# BranchProof deduction with a prompt that asks for step-by-step reasoning

_BP_COT_ANSWER_RE = re.compile(r"(?:final answer|answer)\s*:\s*(.+)", re.IGNORECASE)


def doc_to_text_deduction_bp_cot(doc: dict) -> str:
    return (
        f"{str(doc['context']).strip()}\n\n"
        f"Question: {str(doc['question']).strip()}\n"
        "Reason step by step, then give the final answer on its own last line "
        "in the form \"Answer: <answer>\"."
    )


def process_deduction_bp_cot(doc: dict, results: list[str]) -> dict[str, float]:
    raw = str(results[0]) if results else ""
    # The task has no stop strings, so a checkpoint whose eos is <|endoftext|>
    # writes <|im_end|> as text and keeps generating. Score the first turn only.
    for stop in ("<|im_end|>", "<|endoftext|>"):
        raw = raw.split(stop, 1)[0]
    matches = _BP_COT_ANSWER_RE.findall(raw)
    if matches:
        pred_src = matches[-1].strip().split("\n")[0]
        tag_found = 1.0
    else:
        lines = [l for l in raw.strip().splitlines() if l.strip()]
        pred_src = lines[-1] if lines else ""
        tag_found = 0.0
    pred = normalize_answer(pred_src)
    gold = normalize_answer(str(doc["answer"]))
    return {
        "exact_match": float(bool(pred) and pred == gold),
        "tag_found": tag_found,
        "extracted_nonempty": float(bool(pred)),
    }


# ProofWriter probes
#   pw_cot: the model may reason before answering, so its derivation can be
#           checked.
#   pw_mc:  True/False/Unknown are scored by log-likelihood, which gives a
#           threshold-free comparison between gold-true and gold-false items.

_PW_COT_ANSWER_RE = re.compile(r"answer\s*[:\-]?\s*\**\s*(true|false|unknown)", re.IGNORECASE)


def doc_to_text_deduction_pw_cot(doc: dict) -> str:
    return (
        f"{str(doc['context']).strip()}\n\n"
        f"Question: {str(doc['question']).strip()}\n"
        "Based only on the statements above, is the claim true, false, or unknown? "
        "Reason step by step from the statements, then give the final answer on its "
        "own last line in the form \"Answer: True\", \"Answer: False\" or \"Answer: Unknown\"."
    )


def process_deduction_pw_cot(doc: dict, results: list[str]) -> dict[str, float]:
    raw = str(results[0]) if results else ""
    marked = _PW_COT_ANSWER_RE.findall(raw)
    if marked:
        pred = marked[-1].lower()
        tag_found = 1.0
    else:
        tail = _TFU_RE.findall(raw)
        pred = tail[-1].lower() if tail else ""
        tag_found = 0.0
    gold = str(doc["answer"]).strip().lower()
    return {
        "exact_match": float(bool(pred) and pred == gold),
        "tag_found": tag_found,
        "extracted_nonempty": float(bool(pred)),
        "response_words": float(len(raw.split())),
    }


_PW_CHOICES = ["True", "False", "Unknown"]


def doc_to_choice_deduction_pw(doc: dict) -> list[str]:
    return list(_PW_CHOICES)


def doc_to_target_deduction_pw_mc(doc: dict) -> int:
    return [c.lower() for c in _PW_CHOICES].index(str(doc["answer"]).strip().lower())


# BranchProof in the midtraining document format. Midtrained base models never
# saw the chat format, so this task prompts them with the document layout used
# in midtraining: "<question>\n1. fact\n2. rule ...\nWhich state applies to
# cN?\n</question>\n\n", followed by a derivation and an <answer> block.

_NATIVE_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*(?:</answer>|$)", re.DOTALL)


def doc_to_text_deduction_bp_native(doc: dict) -> str:
    lines = [l.strip() for l in str(doc["context"]).strip().splitlines() if l.strip()]
    numbered = "\n".join(f"{i + 1}. {l}" for i, l in enumerate(lines))
    return f"<question>\n{numbered}\n{str(doc['question']).strip()}\n</question>\n\n"


def process_deduction_bp_native(doc: dict, results: list[str]) -> dict[str, float]:
    raw = str(results[0]) if results else ""
    m = _NATIVE_ANSWER_RE.search(raw)
    pred = normalize_answer(m.group(1).strip().split("\n")[0]) if m else ""
    gold = normalize_answer(str(doc["answer"]))
    return {
        "exact_match": float(bool(pred) and pred == gold),
        "answer_tag": float(m is not None),
        "formal_block": float("<formal>" in raw),
        "think_block": float("<think>" in raw),
        "proof_block": float("<proof>" in raw),
        "response_words": float(len(raw.split())),
    }


# Mode-conditioned prompts. These reproduce the two notation instructions of
# the mode-conditioned mixture on the graded BranchProof items;
# process_deduction_bp_native scores them.

_SWITCH_FORMAL = (
    "Answer with a formal derivation: declare the constants and predicates, "
    "list the premises, then give numbered proof lines with their rule "
    "justifications, and finish with the answer field.\n\n"
)
_SWITCH_ENGLISH = (
    "Answer with a step-by-step explanation: work through the premises one "
    "inference at a time in plain sentences, and finish with the answer "
    "field.\n\n"
)


def doc_to_text_bp_switch_formal(doc: dict) -> str:
    return _SWITCH_FORMAL + doc_to_text_deduction_bp_native(doc)


def doc_to_text_bp_switch_english(doc: dict) -> str:
    return _SWITCH_ENGLISH + doc_to_text_deduction_bp_native(doc)


# GPQA-Diamond (four-way multiple choice). The prompt allows working and asks
# for a final "Answer: X". Extraction takes the last such marker and otherwise
# the last standalone letter.

_GPQA_MARKED_RE = re.compile(r"(?:answer|final answer)\s*[:\-]?\s*\(?([A-D])\)?\b", re.IGNORECASE)
_GPQA_LETTER_RE = re.compile(r"\b([A-D])\b")


def doc_to_text_gpqa(doc: dict) -> str:
    return (
        f"{str(doc['question']).strip()}\n\n"
        "Work through the options briefly, then end with your final choice on "
        "its own line in the form 'Answer: X', where X is A, B, C or D.\n"
    )


def process_gpqa(doc: dict, results: list[str]) -> dict[str, float]:
    raw = str(results[0]) if results else ""
    marked = _GPQA_MARKED_RE.findall(raw)
    if marked:
        pred = marked[-1].upper()
    else:
        loose = _GPQA_LETTER_RE.findall(raw.upper())
        pred = loose[-1] if loose else ""
    gold = str(doc["answer"]).strip().upper()
    return {
        "exact_match": float(bool(pred) and pred == gold),
        "extracted_nonempty": float(bool(pred)),
        "answer_marker_found": float(bool(marked)),
    }


# FOLIO uses the ProofWriter prompt with "uncertain" as the third label.

_FOLIO_LABEL_RE = re.compile(r"\b(true|false|uncertain)\b", re.IGNORECASE)


def doc_to_text_folio(doc: dict) -> str:
    return (
        f"{str(doc['context']).strip()}\n\n"
        f"Question: {str(doc['question']).strip()}\n"
        "Based only on the statements above, is the claim true, false, or uncertain? "
        "Answer with exactly one word: True, False, or Uncertain.\n"
        "Answer:"
    )


def process_folio(doc: dict, results: list[str]) -> dict[str, float]:
    raw = str(results[0]) if results else ""
    match = _FOLIO_LABEL_RE.search(raw)
    pred = match.group(1).lower() if match else ""
    gold = str(doc["answer"]).strip().lower()
    return {
        "exact_match": float(bool(pred) and pred == gold),
        "extracted_nonempty": float(bool(pred)),
    }
