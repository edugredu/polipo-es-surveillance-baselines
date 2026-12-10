#!/usr/bin/env python3
"""Predictions of B0-crude: the frozen crude extractor + rules of the schema sufficiency check (D21).

`crude_v1_6.py` is a verbatim copy of `preannotation/schema_sufficiency_check_v1_6.py`
(sha256 in README.md). It was written with knowledge of the whole corpus, test included, so its
scores are optimistic. Writes record_id and prediction only, never report text.
Usage: python3 systems/B0_rules/run_crude.py [--out systems/B0_rules/predictions/crude_v1_6.csv]
"""
import argparse, csv, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from crude_v1_6 import decide, extract  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=pathlib.Path, default=HERE / "predictions/crude_v1_6.csv")
a = ap.parse_args()
corpus = ROOT / "Datos/corpus"
ids = [r["record_id"] for r in csv.DictReader(open(corpus / "corpus.csv", encoding="utf-8"))]
with open(a.out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["record_id", "prediction"])
    for i in ids:
        w.writerow([i, decide(extract(corpus, i))])
print(f"wrote {len(ids)} predictions to {a.out}")
