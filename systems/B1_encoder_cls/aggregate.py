#!/usr/bin/env python3
"""Combine B1 seeds and apply the pre-registered selection rule (README.md).

For each candidate in a mode directory, averages the probability of `3y` over seeds (clean
variant), writes `<mode>/<model>_mean.csv` for systems/eval/evaluate.py, and prints per-seed and
seed-averaged metrics. In `cv4` it ranks candidates by the pre-registered criterion: macro-F1 of
the seed-averaged probabilities at 0.5 over folds 0-3; ties within 0.005 broken by AUROC, then
by the smaller model. Standard library only; prints IDs and numbers, never text.
Usage: python3 systems/B1_encoder_cls/aggregate.py --mode cv4
"""
import argparse, collections, csv, pathlib, statistics, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "systems/eval"))
from evaluate import NORMALISE, auroc, brier, metrics  # noqa: E402

LARGE = {"RigoBERTa-Clinical", "xlm-roberta-large-spanish-clinical", "RigoBERTa-2.0", "xlm-roberta-large"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--dir", type=pathlib.Path, default=HERE / "predictions")
    a = ap.parse_args()
    if a.mode == "final":
        sys.exit("final predictions are aggregated only at the test run")
    d = a.dir / a.mode
    sp = {r["record_id"]: r for r in csv.DictReader(open(ROOT / "systems/splits/splits_v1.csv", encoding="utf-8"))}
    runs = collections.defaultdict(dict)
    for f in sorted(d.glob("*_seed*.csv")):
        slug, seed = f.stem.rsplit("_seed", 1)
        runs[slug][seed] = {r["record_id"]: float(r["prob_3y"]) for r in csv.DictReader(open(f, encoding="utf-8"))
                            if r["variant"] == "clean"}
    table = []
    print(f"{'candidate':<40}{'seeds':>6}{'macroF1 (mean probs)':>22}{'AUROC':>8}{'Brier':>8}{'sens':>7}{'spec':>7}"
          f"{'macroF1 per seed mean±SD':>27}")
    for slug, seeds in sorted(runs.items()):
        ids = sorted(set.intersection(*(set(v) for v in seeds.values())))
        gold = {i: NORMALISE[sp[i]["label"]] for i in ids}
        mean = {i: statistics.mean(s[i] for s in seeds.values()) for i in ids}
        m = metrics([(gold[i], "3y" if mean[i] >= 0.5 else "10y", 1.0) for i in ids])
        per = [metrics([(gold[i], "3y" if s[i] >= 0.5 else "10y", 1.0) for i in ids])["macro_f1"] for s in seeds.values()]
        au = auroc([(gold[i], mean[i]) for i in ids]); br = brier([(gold[i], mean[i]) for i in ids])
        sd = statistics.stdev(per) if len(per) > 1 else 0.0
        table.append((slug, m["macro_f1"], au))
        print(f"{slug:<40}{len(seeds):>6}{m['macro_f1']:>22.3f}{au:>8.3f}{br:>8.4f}{m['sensitivity'][0]:>7.3f}"
              f"{m['specificity'][0]:>7.3f}{statistics.mean(per):>19.3f} ± {sd:.3f}")
        with open(d / f"{slug}_mean.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow(["record_id", "prob_3y", "prediction"])
            for i in ids:
                w.writerow([i, f"{mean[i]:.6f}", "3y" if mean[i] >= 0.5 else "10y_or_screening"])
    if a.mode == "cv4" and table:
        best = max(t[1] for t in table)
        tied = [t for t in table if best - t[1] <= 0.005]
        tied.sort(key=lambda t: (-t[2], t[0] in LARGE))
        print(f"\nselection (pre-registered): {tied[0][0]}  (candidates within 0.005 of the best macro-F1: {[t[0] for t in tied]})")


if __name__ == "__main__":
    main()
