#!/usr/bin/env python3
"""Common evaluator for POLIPO-ES surveillance-decision systems.

Scores a predictions CSV (columns `record_id`, `prediction`; optional `triggers`) against the
corpus labels of the cases selected from `systems/splits/splits_v1.csv`. Positive class: `3y`.

Metrics (systems/README.md, after Harkema 2011, Imler 2014/2015, Karwa 2020, Peterson 2021,
Zecevic 2026, Rao 2026): confusion matrix; sensitivity (recall), specificity, PPV (precision),
NPV, accuracy with 95 % Wilson intervals; F1 per class and macro-F1; Cohen's kappa with an
asymptotic 95 % interval; error direction (FN = under-surveillance, FP = over-surveillance);
accuracy per stratum and per END-only/END+AP; the same headline metrics with each near-duplicate
group weighted once (1/group_size); exact McNemar against a second system (--compare).

With a `prob_3y` column it also reports AUROC and the Brier score (calibration, Guo 2017).
Labels: `corrected` = corpus.csv (all 8 adjudicated relabels applied); `no_author_relabels` = the
4 relabels made by the authors reverted to the hospital's original label (F.4).
Non-binary outputs (`special_review_required`, `cannot_determine`) count as `3y` (a case sent to
review is not discharged); their number is always reported.

The test split is refused unless --final is given: it is scored once, after every choice is
frozen (D22, D24). Standard library only; prints IDs and numbers, never report text.

Usage:
  python3 systems/eval/evaluate.py --pred P.csv --folds 0,1,2,3 [--compare Q.csv] [--errors E.csv]
  python3 systems/eval/evaluate.py --pred P.csv --split train
  python3 systems/eval/evaluate.py --pred P.csv --split test --final
"""
import argparse, collections, csv, math, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPLITS = ROOT / "systems/splits/splits_v1.csv"
ADJUDICATION = ROOT / "docs/corpus_adjudication.csv"
POS = "3y"
NORMALISE = {"3y": "3y", "3 AÑOS": "3y", "10y_or_screening": "10y", "NINGUNO": "10y",
             "special_review_required": "3y", "cannot_determine": "3y"}
NON_BINARY = {"special_review_required", "cannot_determine"}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def metrics(pairs):
    """pairs: list of (gold, pred, weight) with gold/pred in {3y, 10y}."""
    tp = sum(w for g, p, w in pairs if g == POS and p == POS)
    fn = sum(w for g, p, w in pairs if g == POS and p != POS)
    fp = sum(w for g, p, w in pairs if g != POS and p == POS)
    tn = sum(w for g, p, w in pairs if g != POS and p != POS)
    n = tp + fn + fp + tn
    m = dict(n=n, tp=tp, fn=fn, fp=fp, tn=tn,
             sensitivity=wilson(tp, tp + fn), specificity=wilson(tn, tn + fp),
             ppv=wilson(tp, tp + fp), npv=wilson(tn, tn + fn), accuracy=wilson(tp + tn, n))
    f1p = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if tn else 0.0
    m.update(f1_3y=f1p, f1_10y=f1n, macro_f1=(f1p + f1n) / 2)
    po = (tp + tn) / n if n else float("nan")
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n) if n else float("nan")
    k = (po - pe) / (1 - pe) if n and pe != 1 else float("nan")
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2)) if n and pe != 1 else float("nan")
    m["kappa"] = (k, max(-1.0, k - 1.96 * se), min(1.0, k + 1.96 * se))
    return m


def auroc(pairs):
    """Mann-Whitney AUROC; pairs of (gold in {3y,10y}, probability of 3y). Ties count one half."""
    pos = [p for g, p in pairs if g == POS]; neg = [p for g, p in pairs if g != POS]
    if not pos or not neg:
        return float("nan")
    ranked = sorted([(p, 1) for p in pos] + [(p, 0) for p in neg])
    rank, i, r_pos = 1, 0, 0.0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg = (rank + rank + (j - i) - 1) / 2
        r_pos += avg * sum(1 for k in range(i, j) if ranked[k][1])
        rank += j - i; i = j
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def brier(pairs):
    return sum((p - (1.0 if g == POS else 0.0)) ** 2 for g, p in pairs) / len(pairs)


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}-{t[2]:.3f}]"


def load_pred(path):
    rows = {r["record_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    bad = {r["prediction"] for r in rows.values()} - set(NORMALISE)
    if bad:
        sys.exit(f"{path}: unknown prediction values {sorted(bad)}")
    return rows


def gold_labels(cases):
    corrected = {i: NORMALISE[r["label"]] for i, r in cases.items()}
    reverted = dict(corrected)
    for r in csv.DictReader(open(ADJUDICATION, encoding="utf-8")):
        if r["action"] == "relabel" and r["source"].startswith("autores") and r["record_id"] in reverted:
            reverted[r["record_id"]] = NORMALISE[r["original_label"]]
    return {"corrected": corrected, "no_author_relabels": reverted}


def report(name, cases, pred, gold, compare=None):
    ids = sorted(cases)
    pairs = [(gold[i], NORMALISE[pred[i]["prediction"]], 1.0) for i in ids]
    m = metrics(pairs)
    print(f"\n== labels: {name}  (n={len(ids)}, 3y={sum(gold[i] == POS for i in ids)})")
    print(f"   confusion  TP {m['tp']:.0f}  FN {m['fn']:.0f}  FP {m['fp']:.0f}  TN {m['tn']:.0f}"
          f"   (FN = under-surveillance, FP = over-surveillance)")
    for k in ("sensitivity", "specificity", "ppv", "npv", "accuracy", "kappa"):
        print(f"   {k:<12} {fmt(m[k])}")
    print(f"   F1 3y {m['f1_3y']:.3f}   F1 10y {m['f1_10y']:.3f}   macro-F1 {m['macro_f1']:.3f}")
    strict = sum(1 for i in ids if gold[i] == POS and pred[i]["prediction"] == "3y")
    pos = sum(1 for i in ids if gold[i] == POS)
    if pos:
        print(f"   sensitivity with abstentions as errors {fmt(wilson(strict, pos))}"
              f"  ({sum(1 for i in ids if gold[i] == POS and pred[i]['prediction'] in NON_BINARY)} abstentions on 3y cases)")
    if all(pred[i].get("prob_3y") not in (None, "") for i in ids):
        pp = [(gold[i], float(pred[i]["prob_3y"])) for i in ids]
        print(f"   AUROC {auroc(pp):.3f}   Brier {brier(pp):.4f}   (probability column prob_3y)")
    gw = metrics([(gold[i], NORMALISE[pred[i]["prediction"]], 1 / int(cases[i]["group_size"])) for i in ids])
    print(f"   group-weighted (each duplicate group once, n={gw['n']:.1f}): sensitivity {gw['sensitivity'][0]:.3f}"
          f"  specificity {gw['specificity'][0]:.3f}  accuracy {gw['accuracy'][0]:.3f}  macro-F1 {gw['macro_f1']:.3f}")
    if compare:
        a = [gold[i] == NORMALISE[pred[i]["prediction"]] for i in ids]
        b = [gold[i] == NORMALISE[compare[i]["prediction"]] for i in ids]
        only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
        print(f"   McNemar vs --compare: right only here {only_a}, right only there {only_b},"
              f" exact p = {mcnemar_exact(only_a, only_b):.4f}")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, type=pathlib.Path)
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--folds", help="comma-separated CV folds of the train split, e.g. 0,1,2,3")
    sel.add_argument("--split", choices=["train", "test"])
    ap.add_argument("--final", action="store_true", help="required to score the test split")
    ap.add_argument("--compare", type=pathlib.Path, help="second predictions CSV for McNemar")
    ap.add_argument("--errors", type=pathlib.Path, help="write misclassified IDs (no text) to this CSV")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        sys.exit("The test split is scored once, after all choices are frozen. Add --final to confirm.")

    splits = {r["record_id"]: r for r in csv.DictReader(open(SPLITS, encoding="utf-8"))}
    if a.folds:
        folds = {f.strip() for f in a.folds.split(",")}
        cases = {i: r for i, r in splits.items() if r["split"] == "train" and r["cv_fold"] in folds}
        scope = f"train folds {sorted(folds)}"
    else:
        cases = {i: r for i, r in splits.items() if r["split"] == a.split}
        scope = f"{a.split} split"
    pred = load_pred(a.pred)
    missing = sorted(set(cases) - set(pred))
    if missing:
        sys.exit(f"{len(missing)} selected cases have no prediction, e.g. {missing[:5]}")
    compare = load_pred(a.compare) if a.compare else None
    if compare and set(cases) - set(compare):
        sys.exit("--compare lacks predictions for some selected cases")

    print(f"predictions {a.pred}  |  {scope}  |  non-binary counted as 3y")
    nb = collections.Counter(pred[i]["prediction"] for i in cases if pred[i]["prediction"] in NON_BINARY)
    print(f"non-binary outputs: {sum(nb.values())} {dict(nb)}")
    golds = gold_labels(cases)
    for name, gold in golds.items():
        report(name, cases, pred, gold, compare)

    gold = golds["corrected"]
    print("\n== per stratum (corrected labels)")
    by = collections.defaultdict(list)
    for i, r in cases.items():
        by[r["stratum"]].append(i)
        by["END+AP" if r["has_ap"] == "yes" else "END-only"].append(i)
    for s in sorted(by):
        ids = by[s]
        ok = sum(gold[i] == NORMALISE[pred[i]["prediction"]] for i in ids)
        acc = wilson(ok, len(ids))
        print(f"   {s:<24} n {len(ids):>4}  errors {len(ids) - ok:>3}  accuracy {fmt(acc)}")

    if a.errors:
        with open(a.errors, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["record_id", "gold", "prediction", "error", "stratum", "triggers", "label_source"])
            for i in sorted(cases):
                p = NORMALISE[pred[i]["prediction"]]
                if p != gold[i]:
                    w.writerow([i, gold[i], pred[i]["prediction"], "FN" if gold[i] == POS else "FP",
                                cases[i]["stratum"], pred[i].get("triggers", ""), cases[i]["label_source"]])
        print(f"\nerrors written to {a.errors}")


if __name__ == "__main__":
    main()
