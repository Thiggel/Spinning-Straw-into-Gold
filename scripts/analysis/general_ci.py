#!/usr/bin/env python3
"""Paired item-bootstrap CIs for general benchmarks in the original dose sweep.

For each benchmark, per-item correctness is averaged over the available seeds
of an arm and of the control (Dolci-only, p00); the gain is the mean of the
per-item differences, with a 2000-resample bootstrap over items. Benchmarks
with subtasks (mmlu_*, bbh_*) pool items over subtasks (item-weighted mean).
Uses only the standard library.

Usage: general_ci.py EVAL_ROOT OUT_CSV, where EVAL_ROOT/<arm>_seed<N>/<suite>/
is the output of scripts/eval.sh for one run, for example
EVAL_ROOT/logic_p25_seed3407/standard/.
"""
import glob, json, os, random, sys, csv
from collections import defaultdict

ROOT = sys.argv[1]
OUT = sys.argv[2]
ARMS = ["control_p00", "logic_p05", "logic_p25", "nl_exact_p10", "nl_exact_p25"]
SUITES = {"standard": True, "code_nochat": False, "bbh_nochat": False}
METRICS = ["pass@1", "pass_at_1", "exact_match", "acc"]
FILTER_PREF = ["strict-match", "create_test", "get-answer", "flexible-extract", "none"]


def group(task):
    for g in ("mmlu", "bbh"):
        if task.startswith(g):
            return g
    return task


def load(path):
    rows = defaultdict(dict)  # (doc_id) -> filter -> value
    metric = None
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if metric is None:
                metric = next((m for m in METRICS if m in d), None)
                if metric is None:
                    return None, None
            v = d.get(metric)
            if isinstance(v, (list, tuple)):
                v = v[0]
            rows[d["doc_id"]][d.get("filter", "none")] = float(v)
    filters = set(f for r in rows.values() for f in r)
    filt = next((f for f in FILTER_PREF if f in filters), sorted(filters)[0])
    return {k: r[filt] for k, r in rows.items() if filt in r}, f"{metric}/{filt}"


data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # suite.group -> arm -> item -> [vals]
metric_of = {}
for suite in SUITES:
    for arm in ARMS:
        for run in sorted(glob.glob(f"{ROOT}/{arm}_seed*/{suite}")):
            for f in glob.glob(f"{run}/*/samples_*.jsonl"):
                task = os.path.basename(f)[len("samples_"):].rsplit("_20", 1)[0]
                vals, m = load(f)
                if vals is None:
                    continue
                key = f"{suite}:{group(task)}"
                metric_of[key] = m
                for doc, v in vals.items():
                    data[key][arm][(task, doc)].append(v)

rng = random.Random(0)
out = []
for key in sorted(data):
    ctrl = data[key]["control_p00"]
    if not ctrl:
        continue
    cmean = {i: sum(v) / len(v) for i, v in ctrl.items()}
    base = 100 * sum(cmean.values()) / len(cmean)
    nseed_c = max(len(v) for v in ctrl.values())
    for arm in ARMS[1:]:
        a = data[key][arm]
        items = [i for i in cmean if i in a]
        if not items:
            continue
        diffs = [sum(a[i]) / len(a[i]) - cmean[i] for i in items]
        n = len(diffs)
        gain = 100 * sum(diffs) / n
        boots = sorted(100 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
        lo, hi = boots[49], boots[1949]
        out.append({"benchmark": key, "metric": metric_of[key], "n_items": n,
                    "control": round(base, 1), "control_seeds": nseed_c, "arm": arm,
                    "arm_seeds": max(len(a[i]) for i in items),
                    "gain": round(gain, 2), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
                    "excludes_zero": lo > 0 or hi < 0})
        print(f"{key:28s} {arm:13s} n={n:6d} ctrl={base:5.1f} gain={gain:+6.2f} [{lo:+6.2f},{hi:+6.2f}]", flush=True)

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
