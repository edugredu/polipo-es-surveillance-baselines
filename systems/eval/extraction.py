#!/usr/bin/env python3
"""Slot-level extraction scoring for POLIPO-ES v1.6 annotations.

Compares a predicted annotation with a gold one, variable by variable, as Harkema 2011 and
Peterson 2021 report extraction (precision, recall, F1 per variable). Systems without character
offsets (B0-rules) are scored on normalised values, not on span positions:

| Variable | Unit compared |
|---|---|
| size | multiset of END lesion sizes in mm (`parse_size`) |
| lesion_count | total number of END lesions (sum of counts), exact match per case |
| retrieval | multiset of non-default retrieval values (`not_recovered`, `not_resected`) |
| histology | multiset of (entity, villous / depth) over the AP |
| dysplasia | multiset of (grade, polarity) |
| jars | number of AP jars, exact match per case |
| links | number of lesion-jar links, exact match per case |
| decision | interval label derived by the guideline engine, exact match per case |

`score_cases(pairs)` takes (case_id, gold Annotation, predicted Annotation) triples, so the same
scorer serves the guideline worked examples now and the adjudicated INCEpTION exports later.
Standard library only; prints numbers and case IDs, never text.
"""
from __future__ import annotations

import collections, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "preannotation"))
from derive_surveillance_decision_v1_6 import Annotation, derive, parse_count, parse_size  # noqa: E402

MULTISET = ("size", "retrieval", "histology", "dysplasia")
EXACT = ("lesion_count", "jars", "links", "decision")


def slots(ann: Annotation) -> dict:
    lesions = [s for s in ann.spans.values() if s.label == "LESION" and s.text != "placeholder"]
    sizes, count, retr = [], 0, []
    for le in lesions:
        for z in ann.targets(le.id, "HAS_SIZE"):
            v, _ = parse_size(z.text)
            if v is not None:
                sizes.append(round(v, 1))
        count += max([parse_count(c.text) or 1 for c in ann.targets(le.id, "HAS_COUNT")], default=1)
        retr += [r.attrs.get("value") for r in ann.targets(le.id, "HAS_RETRIEVAL")
                 if r.attrs.get("value") in ("not_recovered", "not_resected")]
    hist = [(s.label, s.attrs.get("villous") or s.attrs.get("depth") or "")
            for s in ann.spans.values() if s.label.startswith("HISTOLOGY_")]
    dys = [(s.attrs.get("grade", ""), s.attrs.get("polarity", "affirmed"))
           for s in ann.spans.values() if s.label == "DYSPLASIA"]
    return dict(size=collections.Counter(sizes), retrieval=collections.Counter(retr),
                histology=collections.Counter(hist), dysplasia=collections.Counter(dys),
                lesion_count=count, jars=sum(s.label == "AP_SAMPLE_LABEL" for s in ann.spans.values()),
                links=sum(r == "LIKELY_SAME_LESION" for _, r, _ in ann.relations),
                decision=derive(ann).interval_label)


def score_cases(pairs, verbose=True):
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    exact = collections.Counter()
    misses = collections.defaultdict(list)
    for cid, gold, pred in pairs:
        g, p = slots(gold), slots(pred)
        for v in MULTISET:
            inter = g[v] & p[v]
            tp[v] += sum(inter.values()); fp[v] += sum((p[v] - inter).values()); fn[v] += sum((g[v] - inter).values())
            if g[v] != p[v]:
                misses[v].append(cid)
        for v in EXACT:
            exact[v] += g[v] == p[v]
            if g[v] != p[v]:
                misses[v].append(cid)
    n = len(pairs)
    res = {}
    for v in MULTISET:
        P = tp[v] / (tp[v] + fp[v]) if tp[v] + fp[v] else float("nan")
        R = tp[v] / (tp[v] + fn[v]) if tp[v] + fn[v] else float("nan")
        F = 2 * P * R / (P + R) if P + R else 0.0
        res[v] = dict(tp=tp[v], fp=fp[v], fn=fn[v], precision=P, recall=R, f1=F)
    for v in EXACT:
        res[v] = dict(correct=exact[v], n=n, accuracy=exact[v] / n if n else float("nan"))
    if verbose:
        print(f"{'variable':<14}{'TP':>4}{'FP':>4}{'FN':>4}{'P':>7}{'R':>7}{'F1':>7}   cases with a difference")
        for v in MULTISET:
            r = res[v]
            print(f"{v:<14}{r['tp']:>4}{r['fp']:>4}{r['fn']:>4}{r['precision']:>7.2f}{r['recall']:>7.2f}{r['f1']:>7.2f}   {misses[v]}")
        for v in EXACT:
            r = res[v]
            print(f"{v:<14}{'':>12}exact {r['correct']}/{r['n']} ({r['accuracy']:.2f})   {misses[v]}")
    return res, misses
