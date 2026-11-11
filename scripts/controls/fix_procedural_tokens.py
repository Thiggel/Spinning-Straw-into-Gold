"""Match the procedural control slice to the replaced rows in tokens.

build_controls.py matches each procedural example to the deduction example it
replaces in characters. Digit-heavy procedural text uses more tokens per
character, so a few percent of rows would exceed max_length=8192. This script
rewrites only the rows whose procedural text has more tokens than the row it
replaces, redrawing the same task kind at the largest size that fits. All other
rows are left unchanged, so the mixture remains a row-for-row copy of the dose
mixture.
"""
import argparse, json, random, re, sys
from multiprocessing import Pool
from pathlib import Path
from datasets import load_from_disk, Dataset, DatasetDict
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(__file__).parent))
from build_controls import GENS, render_procedural

TOK = None
def _init(tok_path):
    global TOK
    TOK = AutoTokenizer.from_pretrained(tok_path)

def ntok(p, t):
    return len(TOK(p, add_special_tokens=False)["input_ids"]) + len(TOK(t, add_special_tokens=False)["input_ids"])

KIND_RE = {"_add": re.compile(r"^Add \d+ and"), "_sort": re.compile(r"^Sort these words"),
           "_base": re.compile(r"^Convert \d+ to base"), "_count": re.compile(r"^Write the run-length")}

def kind_of(prompt):
    q = prompt.split("<question>\n", 1)[-1]
    for k, rx in KIND_RE.items():
        if rx.search(q):
            return k
    raise ValueError(prompt[:200])

def work(args):
    i, rp, rt, cp, ct, template, seed = args
    ref = ntok(rp, rt); cur = ntok(cp, ct)
    if cur <= ref:
        return i, None, ref, cur
    gen = {g.__name__: g for g in GENS}[kind_of(cp)]
    rng = random.Random(f"{seed}-tokfix-{i}")
    best, misses = None, 0
    for size in range(3, 800):  # step 1; tolerate a few random overshoots before stopping
        p, t = render_procedural(*gen(rng, size), template)
        n = ntok(p, t)
        if n > ref:
            misses += 1
            if misses >= 4:
                break
            continue
        if best is None or n > best[2]:
            best = (p, t, n)
    if best is None:  # even the smallest instance is too long: fall back to the smallest of any kind
        for g in GENS:
            p, t = render_procedural(*g(rng, 3), template); n = ntok(p, t)
            if n <= ref and (best is None or n > best[2]):
                best = (p, t, n)
    assert best is not None, (i, ref)
    return i, (best[0], best[1]), ref, best[2]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    ctrl = load_from_disk(str(a.control)); ref = load_from_disk(str(a.reference))["train"]
    tr = ctrl["train"]; assert len(tr) == len(ref)
    P, T, RP, RT = tr["prompt"], tr["target"], ref["prompt"], ref["target"]
    idx = [i for i in range(len(tr)) if P[i] != RP[i] or T[i] != RT[i]]
    print(f"[fix] replaced-slice rows: {len(idx)}")
    jobs = [(i, RP[i], RT[i], P[i], T[i], a.template, 20260912) for i in idx]
    with Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as pool:
        res = pool.map(work, jobs, chunksize=64)
    P, T = list(P), list(T); nfix = 0; refs = []; news = []
    for i, new, r, n in res:
        refs.append(r); news.append(n)
        if new is not None:
            P[i], T[i] = new; nfix += 1
    over_ref = sum(r > a.max_length - 40 for r in refs); over_new = sum(n > a.max_length - 40 for n in news)
    stats = {"rows_rewritten": nfix, "replaced_slice": len(idx),
             "mean_tokens_reference": round(sum(refs) / len(refs), 1),
             "mean_tokens_control": round(sum(news) / len(news), 1),
             "rows_near_or_over_max_length_reference": over_ref,
             "rows_near_or_over_max_length_control": over_new}
    print(json.dumps(stats, indent=2))
    DatasetDict({"train": Dataset.from_dict({"prompt": P, "target": T}), "eval": ctrl["eval"]}).save_to_disk(str(a.out))
    man = json.loads((a.control / "mixture_manifest.json").read_text())
    man["token_matching"] = stats
    man["design"] += "; procedural rows token-matched from above to the replaced trace (fix_procedural_tokens.py)"
    (a.out / "mixture_manifest.json").write_text(json.dumps(man, indent=2))

if __name__ == "__main__":
    main()
