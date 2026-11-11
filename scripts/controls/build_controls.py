#!/usr/bin/env python3
"""Build the control mixtures of the paper.

Each control copies one dose mixture (formal 25 percent or English 10 percent,
seed 20260912) row for row: the same instruction rows and the same deduction
problems in the same positions. Only the target text of the replaced slice
changes, so a difference from the dose mixture comes from what that slice
contains and from nothing else.

  answer_only      same deduction prompts; the target is only the <answer>
                   block.
  shuffled         same prompts and targets, with the lines inside the <proof>
                   block permuted. Premises, conclusion and answer are kept.
  procedural       program-generated step-by-step tasks without rule
                   application (column addition, selection sort, base
                   conversion, run-length counting), matched in length to the
                   deduction example they replace and rendered in the same
                   tags.
  dolci_reasoning  additional Dolci examples outside the 100k subset, selected
                   by math, logic and puzzle keywords.

The eval split is the Dolci eval split of the dose sweep.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from build_reasoning_mixture_sft import render_traces  # noqa: E402

PROOF_RE = re.compile(r"(<proof>\n)(.*?)(\n</proof>)", re.S)
ANSWER_RE = re.compile(r"<answer>\n?.*?\n?</answer>", re.S)


def answer_only(target: str) -> str:
    m = ANSWER_RE.search(target)
    if not m:
        raise ValueError("no <answer> block")
    return m.group(0)


def shuffle_proof(target: str, rng: random.Random) -> str:
    m = PROOF_RE.search(target)
    if not m:
        raise ValueError("no <proof> block")
    lines = m.group(2).split("\n")
    if len(lines) > 1:
        orig = list(lines)
        for _ in range(10):
            rng.shuffle(lines)
            if lines != orig:
                break
    return target[: m.start()] + m.group(1) + "\n".join(lines) + m.group(3) + target[m.end():]


# ---------------------------------------------------------------- procedural
WORDS = ("amber birch cedar delta ember fjord garnet heron indigo jasper kestrel "
         "lotus marble nectar onyx pebble quartz raven sable thistle umber violet "
         "willow xenon yarrow zephyr").split()


def _add(rng, size):
    n = max(2, size)
    a = [rng.randrange(10) for _ in range(n)]
    b = [rng.randrange(10) for _ in range(n)]
    a[0] = a[0] or 1; b[0] = b[0] or 1
    A = int("".join(map(str, a))); B = int("".join(map(str, b)))
    q = f"Add {A} and {B} column by column, from the rightmost digit."
    steps, carry, out = [], 0, []
    for i in range(n - 1, -1, -1):
        s = a[i] + b[i] + carry
        steps.append(f"column {n - i}: {a[i]} + {b[i]} + carry {carry} = {s}; write {s % 10}, carry {s // 10}")
        out.append(str(s % 10)); carry = s // 10
    if carry:
        steps.append(f"final carry: write {carry}"); out.append(str(carry))
    ans = "".join(reversed(out))
    assert int(ans) == A + B
    return q, steps, ans


def _sort(rng, size):
    n = max(3, size)
    pool = [f"{w}{i}" for w in WORDS for i in range(10)]
    xs = rng.sample(pool, min(n, len(pool)))
    q = "Sort these words alphabetically by repeatedly moving the smallest remaining word to the output: " + ", ".join(xs) + "."
    rest, done, steps = list(xs), [], []
    while rest:
        m = min(rest); rest.remove(m); done.append(m)
        steps.append(f"smallest remaining is {m}; output so far: {' '.join(done)}")
    assert done == sorted(xs)
    return q, steps, " ".join(done)


def _base(rng, size):
    base = rng.choice([2, 3, 5, 7])
    v = rng.randrange(base ** max(2, size - 1), base ** max(3, size))
    q = f"Convert {v} to base {base} by repeated division."
    steps, digits, x = [], [], v
    while x:
        steps.append(f"{x} divided by {base} is {x // base} remainder {x % base}")
        digits.append(str(x % base)); x //= base
    ans = "".join(reversed(digits))
    assert int(ans, base) == v
    return q, steps, ans


def _count(rng, size):
    n = max(4, size * 2)
    s = "".join(rng.choice("abc") for _ in range(n))
    q = f"Write the run-length encoding of the string {s}, scanning left to right."
    steps, runs, i = [], [], 0
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        runs.append(f"{s[i]}{j - i}")
        steps.append(f"positions {i + 1}-{j}: {j - i} x {s[i]}; encoding so far: {''.join(runs)}")
        i = j
    return q, steps, "".join(runs)


GENS = [_add, _sort, _base, _count]


def render_procedural(q, steps, ans, template):
    prompt = f"<question>\n{q}\n</question>\n\n"
    if template == "logic":
        body = "\n".join(f"s{i + 1} : {st}" for i, st in enumerate(steps))
        target = f"<formal>\n<steps>\n{body}\n</steps>\n<result>\n{ans}\n</result>\n</formal>\n<answer>\n{ans}\n</answer>"
    else:
        body = "\n".join(st[0].upper() + st[1:] + "." for st in steps)
        target = f"<think>\n<steps>\n{body}\n</steps>\n<result>\nThe result is {ans}.\n</result>\n</think>\n<answer>\n{ans}\n</answer>"
    return prompt, target


def procedural_like(ref_len: int, template: str, rng: random.Random):
    gen = rng.choice(GENS)
    best = None
    for size in range(3, 400, 2):
        p, t = render_procedural(*gen(rng, size), template)
        best = (p, t, gen.__name__)
        if len(p) + len(t) >= ref_len:
            break
    return best


# ---------------------------------------------------------- dolci reasoning
REASON_RE = re.compile(
    r"\b(prove|proof|logic(al)?|deduc\w*|infer\w*|puzzle|riddle|if and only if|"
    r"syllogism|true or false|which of the following must|calculate|solve|equation|"
    r"probability|integer|how many|step[- ]by[- ]step)\b", re.I)


def h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dolci", type=Path, required=True)
    ap.add_argument("--dolci-extra", type=Path, default=None)
    ap.add_argument("--bp-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--template", required=True, choices=["logic", "nl_exact"])
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--controls", nargs="+", default=["answer_only", "shuffled", "procedural", "dolci_reasoning"])
    ap.add_argument("--total", type=int, default=100000)
    ap.add_argument("--band", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20260912)
    ap.add_argument("--verify-against", type=Path, default=None,
                    help="the dose-sweep mixture this control must reproduce")
    args = ap.parse_args()

    dolci = load_from_disk(str(args.dolci))
    k = int(round(args.frac * args.total))
    n_dolci = args.total - k
    kept = dolci["train"].select(range(n_dolci))
    traces = render_traces(args.bp_root, args.band, args.template, k, args.seed)
    base = [{"prompt": p, "target": t, "_src": "dolci"} for p, t in zip(kept["prompt"], kept["target"])]
    base += [{"prompt": r["prompt"], "target": r["target"], "_src": "trace"} for r in traces]
    order = list(range(len(base)))
    random.Random(args.seed).shuffle(order)  # same permutation as shuffle(rows)
    rows = [base[i] for i in order]

    if args.verify_against is not None:
        ref = load_from_disk(str(args.verify_against))["train"]
        assert len(ref) == len(rows), (len(ref), len(rows))
        bad = sum(1 for i in range(0, len(rows), 97)
                  if ref[i]["prompt"] != rows[i]["prompt"] or ref[i]["target"] != rows[i]["target"])
        print(f"[verify] sampled rows mismatching the reference: {bad}")
        assert bad == 0, "control base does not reproduce the dose mixture"

    tag = f"{args.template}_p{int(round(args.frac * 100)):02d}"
    for ctrl in args.controls:
        rng = random.Random(f"{args.seed}-{ctrl}-{tag}")
        out, stats = [], {}
        extra_iter = None
        if ctrl == "dolci_reasoning":
            have = {h(p) for p in dolci["train"]["prompt"]}
            ex = load_from_disk(str(args.dolci_extra))["train"]
            cand = [i for i, p in enumerate(ex["prompt"]) if h(p) not in have and REASON_RE.search(p)]
            print(f"[dolci_reasoning] {len(cand)} unseen reasoning-like candidates for k={k}")
            if len(cand) < k:
                raise SystemExit("not enough reasoning-like Dolci examples")
            pick = sorted(rng.sample(cand, k))
            extra_iter = iter(ex.select(pick))
            perm = list(range(k)); rng.shuffle(perm)
            extra_rows = list(extra_iter); extra_iter = iter([extra_rows[j] for j in perm])
        for r in rows:
            if r["_src"] == "dolci":
                out.append({"prompt": r["prompt"], "target": r["target"]}); continue
            if ctrl == "answer_only":
                out.append({"prompt": r["prompt"], "target": answer_only(r["target"])})
            elif ctrl == "shuffled":
                out.append({"prompt": r["prompt"], "target": shuffle_proof(r["target"], rng)})
            elif ctrl == "procedural":
                p, t, kind = procedural_like(len(r["prompt"]) + len(r["target"]), args.template, rng)
                stats[kind] = stats.get(kind, 0) + 1
                out.append({"prompt": p, "target": t})
            elif ctrl == "dolci_reasoning":
                e = next(extra_iter)
                out.append({"prompt": e["prompt"], "target": e["target"]})
            else:
                raise SystemExit(f"unknown control {ctrl}")
        assert len(out) == args.total
        rep = [o for o, r in zip(out, rows) if r["_src"] == "trace"]
        ref_chars = sum(len(r["prompt"]) + len(r["target"]) for r in rows if r["_src"] == "trace") / k
        new_chars = sum(len(o["prompt"]) + len(o["target"]) for o in rep) / k
        out_dir = args.out_root / f"{ctrl}_{tag}"
        DatasetDict({"train": Dataset.from_list(out), "eval": dolci["eval"]}).save_to_disk(str(out_dir))
        meta = {
            "control": ctrl, "reproduces": f"dose_sweep_20260912/{tag}", "template": args.template,
            "frac": args.frac, "total": args.total, "n_dolci": n_dolci, "n_replaced": k,
            "seed": args.seed, "band": args.band,
            "mean_chars_replaced_slice_original": round(ref_chars, 1),
            "mean_chars_replaced_slice_control": round(new_chars, 1),
            "procedural_kinds": stats or None,
            "dolci_source": str(args.dolci), "dolci_extra": str(args.dolci_extra) if args.dolci_extra else None,
            "design": "row-for-row copy of the dose mixture; only the replaced slice's text differs",
        }
        (out_dir / "mixture_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta, indent=2))
        for o in rep[:2]:
            print(f"--- {ctrl} example\nPROMPT: {o['prompt'][:600]}\nTARGET: {o['target'][:1200]}")


if __name__ == "__main__":
    main()
