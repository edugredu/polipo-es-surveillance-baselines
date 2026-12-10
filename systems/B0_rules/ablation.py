#!/usr/bin/env python3
"""Ablation of B0-rules v1: how much each module contributes.

Each ablation switches one module off by monkeypatching `rules` (the frozen file is not edited)
and re-scores the train split. First checks that the unpatched run reproduces
`predictions/rules_v1.csv` exactly. Fold 4 is the held-out estimate; folds 0-3 are in-sample
(the rules were tuned there). Prints counts only, never text.
Usage: python3 systems/B0_rules/ablation.py
"""
import csv, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "systems/eval"))
import rules  # noqa: E402
from evaluate import NORMALISE, metrics  # noqa: E402

NEVER = re.compile(r"(?!x)x")
ABLATIONS = {
    "full system (v1)": {},
    "no sectioning (whole END/AP)": {"section": lambda text, start, ends: text},
    "no negation (ConText off)": {"NEG_TRIGGER": NEVER},
    "no distance filter for sizes": {"DIST_BEFORE": NEVER, "DIST_AFTER": NEVER},
    "no retrieval status (all recovered)": {"NOT_RECOVERED": NEVER, "NOT_RESECTED": NEVER},
    "no jar references for linking": {"jar_refs": lambda seg: set()},
    "no location for linking": {"loc_compatible": lambda a, b: False},
    "no linking cues (order / all jars only)": {"jar_refs": lambda seg: set(), "loc_compatible": lambda a, b: False},
    "no non-neoplastic vocabulary": {"NON_NEO": NEVER},
}


def run(ids):
    return {i: rules.predict(i)[0].interval_label for i in ids}


def main():
    sp = {r["record_id"]: r for r in csv.DictReader(open(ROOT / "systems/splits/splits_v1.csv", encoding="utf-8"))}
    train = sorted(i for i, r in sp.items() if r["split"] == "train")
    frozen = {r["record_id"]: r["prediction"] for r in csv.DictReader(open(HERE / "predictions/rules_v1.csv", encoding="utf-8"))}
    base = run(train)
    diff = [i for i in train if base[i] != frozen[i]]
    if diff:
        sys.exit(f"unpatched run differs from rules_v1.csv on {len(diff)} cases: {diff[:5]}")
    print("unpatched run reproduces rules_v1.csv\n")
    gold = {i: NORMALISE[sp[i]["label"]] for i in train}
    sets = {"fold 4 (held out)": [i for i in train if sp[i]["cv_fold"] == "4"],
            "folds 0-3 (in-sample)": [i for i in train if sp[i]["cv_fold"] != "4"]}
    print(f"{'ablation':<42}" + "".join(f"{k:>34}" for k in sets))
    print(f"{'':<42}" + "".join(f"{'FN':>8}{'FP':>6}{'sens':>8}{'spec':>8}{'':>4}" for _ in sets))
    for name, patch in ABLATIONS.items():
        saved = {k: getattr(rules, k) for k in patch}
        for k, v in patch.items():
            setattr(rules, k, v)
        pred = run(train)
        for k, v in saved.items():
            setattr(rules, k, v)
        row = ""
        for ids in sets.values():
            m = metrics([(gold[i], NORMALISE[pred[i]], 1.0) for i in ids])
            row += f"{m['fn']:>8.0f}{m['fp']:>6.0f}{m['sensitivity'][0]:>8.3f}{m['specificity'][0]:>8.3f}{'':>4}"
        print(f"{name:<42}{row}")


if __name__ == "__main__":
    main()
