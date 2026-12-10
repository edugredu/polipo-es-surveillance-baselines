#!/usr/bin/env python3
"""Stage-1 table and the pre-registered selection rule for B2 (README.md).

Reads `predictions/dev/*__k1.csv` (greedy, format A) and their JSON metadata; prints, per
configuration, macro-F1, sensitivity, specificity, AUROC is not defined for k=1 (votes are 0/1),
parse failures, truncations and output tokens per case. Selection: highest macro-F1 among
configurations with parse failures <= 2 %; ties within 0.005 broken by fewer parse failures, then
fewer output tokens per case, then the smaller model. Standard library only; IDs and numbers only.
Usage: python3 systems/B2_llm_direct/select_stage1.py
"""
import csv, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "systems/eval"))
from evaluate import NORMALISE, metrics  # noqa: E402

SIZE_B = {"Qwen3.6-27B": 28, "gemma-4-31B-it": 31, "gpt-oss-120b": 117, "ALIA-40b-instruct-2606": 40,
          "Llama-3.3-70B-Instruct": 71, "medgemma-27b-text-it": 27}
sp = {r["record_id"]: r for r in csv.DictReader(open(ROOT / "systems/splits/splits_v1.csv", encoding="utf-8"))}
rows = []
for f in sorted((HERE / "predictions/dev").glob("*__fmtA__*__k1.csv")):
    meta = json.loads(f.with_suffix(".json").read_text())
    pred = {r["record_id"]: r["prediction"] for r in csv.DictReader(open(f, encoding="utf-8"))}
    m = metrics([(NORMALISE[sp[i]["label"]], NORMALISE[p], 1.0) for i, p in pred.items()])
    n = meta["n_cases"]
    rows.append(dict(config=f.stem, model=f.stem.split("__")[0], macro_f1=m["macro_f1"], sens=m["sensitivity"][0],
                     spec=m["specificity"][0], fn=m["fn"], fp=m["fp"], parse=meta["parse_fail"] / meta["generations"],
                     trunc=meta.get("truncated", 0), tok=meta["output_tokens"] / n, secs=meta["elapsed_s"]))
print(f"{'configuration':<58}{'macroF1':>8}{'sens':>7}{'spec':>7}{'FN':>5}{'FP':>5}{'parse%':>8}{'trunc':>6}{'tok/case':>9}")
for r in sorted(rows, key=lambda r: -r["macro_f1"]):
    print(f"{r['config']:<58}{r['macro_f1']:>8.3f}{r['sens']:>7.3f}{r['spec']:>7.3f}{r['fn']:>5.0f}{r['fp']:>5.0f}"
          f"{100 * r['parse']:>7.1f}%{r['trunc']:>6}{r['tok']:>9.0f}")
ok = [r for r in rows if r["parse"] <= 0.02]
if ok:
    best = max(r["macro_f1"] for r in ok)
    tied = sorted([r for r in ok if best - r["macro_f1"] <= 0.005],
                  key=lambda r: (r["parse"], r["tok"], SIZE_B.get(r["model"], 999)))
    print(f"\nselection (pre-registered): {tied[0]['config']}   tied within 0.005: {[r['config'] for r in tied]}")
    print(f"excluded for parse failures > 2 %: {[r['config'] for r in rows if r['parse'] > 0.02]}")
