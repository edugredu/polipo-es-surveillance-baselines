#!/usr/bin/env python3
"""Pre-registered B1 analyses from the prediction files (README.md). Standard library only;
prints IDs and numbers, never text.

  --robustness   holdout: metrics on fold 4 under the B0 typo perturbations, per candidate
                 (model-seed-averaged probabilities; mean +- SD over the 5 perturbation seeds)
  --strata MODE  errors per stratum of the seed-averaged predictions (`<mode>/*_mean.csv`)
  --curve        learning curve: macro-F1 / AUROC of cv4 runs on 25 %, 50 % and 100 % of the data
Usage: python3 systems/B1_encoder_cls/analyze.py --robustness | --strata holdout | --curve
"""
import argparse, collections, csv, pathlib, statistics, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "systems/eval"))
from evaluate import NORMALISE, auroc, metrics  # noqa: E402

SP = {r["record_id"]: r for r in csv.DictReader(open(ROOT / "systems/splits/splits_v1.csv", encoding="utf-8"))}
GOLD = {i: NORMALISE[r["label"]] for i, r in SP.items()}


def load(d):
    """{slug: {variant: {seed: {id: prob}}}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    for f in sorted(d.glob("*_seed*.csv")):
        slug, seed = f.stem.rsplit("_seed", 1)
        for r in csv.DictReader(open(f, encoding="utf-8")):
            out[slug][r["variant"]].setdefault(seed, {})[r["record_id"]] = float(r["prob_3y"])
    return out


def mean_probs(by_seed):
    ids = set.intersection(*(set(v) for v in by_seed.values()))
    return {i: statistics.mean(s[i] for s in by_seed.values()) for i in ids}


def score(probs):
    m = metrics([(GOLD[i], "3y" if p >= 0.5 else "10y", 1.0) for i, p in probs.items()])
    return m["accuracy"][0], m["sensitivity"][0], m["specificity"][0], m["macro_f1"]


def robustness():
    data = load(HERE / "predictions/holdout")
    print(f"{'candidate':<40}{'typos':>6}{'accuracy':>16}{'sensitivity':>16}{'specificity':>16}")
    for slug, variants in sorted(data.items()):
        a, s, p, _ = score(mean_probs(variants["clean"]))
        print(f"{slug:<40}{0:>6}{a:>16.3f}{s:>16.3f}{p:>16.3f}")
        levels = sorted({int(v[4]) for v in variants if v.startswith("typo")})
        for lv in levels:
            res = [score(mean_probs(variants[v])) for v in variants if v.startswith(f"typo{lv}_")]
            f = lambda k: f"{statistics.mean(r[k] for r in res):.3f} ± {statistics.stdev(r[k] for r in res):.3f}"
            print(f"{'':<40}{lv:>6}{f(0):>16}{f(1):>16}{f(2):>16}")


def strata(mode):
    d = HERE / "predictions" / mode
    for f in sorted(d.glob("*_mean.csv")):
        pred = {r["record_id"]: r["prediction"] for r in csv.DictReader(open(f, encoding="utf-8"))}
        by = collections.defaultdict(lambda: [0, 0])
        for i, p in pred.items():
            by[SP[i]["stratum"]][0] += 1
            by[SP[i]["stratum"]][1] += NORMALISE[p] != GOLD[i]
        print(f.stem.replace("_mean", ""), " ".join(f"{s}:{e}/{n}" for s, (n, e) in sorted(by.items())))


def curve():
    d = HERE / "predictions/curve"
    full = load(HERE / "predictions/cv4")
    rows = collections.defaultdict(dict)
    for slug, v in load(d).items():
        base, frac = slug.rsplit("_frac", 1)
        rows[base][float(frac)] = mean_probs(v["clean"])
    for base, v in full.items():
        if base in rows:
            rows[base][1.0] = mean_probs(v["clean"])
    for base, fr in sorted(rows.items()):
        for f, probs in sorted(fr.items()):
            a, s, p, mf = score(probs)
            au = auroc([(GOLD[i], q) for i, q in probs.items()])
            print(f"{base:<40} fraction {f:>4}  macro-F1 {mf:.3f}  AUROC {au:.3f}  sens {s:.3f}  spec {p:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--strata")
    ap.add_argument("--curve", action="store_true")
    a = ap.parse_args()
    if a.robustness:
        robustness()
    if a.strata:
        strata(a.strata)
    if a.curve:
        curve()
