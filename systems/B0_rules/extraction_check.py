#!/usr/bin/env python3
"""Extraction check of B0-rules v1 against the gold tables of the guideline's worked examples.

The guideline v1.6 (§11) gives, for 15 worked examples, an excerpt of the END and AP text and
its gold spans and relations. B0-rules is run on the excerpt (not on the full report), because
the gold annotates exactly the excerpt; the result is scored slot by slot with
`systems/eval/extraction.py`. Fifteen short, edited excerpts make a sanity check, not a paper
metric; the same scorer will run on the adjudicated phase C and D gold (INCEpTION exports).

B0-rules is imported, not modified. The excerpts are public guideline text. Prints scores and
example titles only.
Usage: python3 systems/B0_rules/extraction_check.py
"""
import pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "systems/eval")); sys.path.insert(0, str(ROOT / "preannotation"))
import rules  # noqa: E402
from extraction import score_cases  # noqa: E402
from derive_surveillance_decision_v1_6 import parse_guideline_examples  # noqa: E402

GUIDE = ROOT / "docs/annotationGuidelines/polipo_es_annotation_guideline_v1_6.md"
DECISION = re.compile(r"^\*\*Decisi(?:ón|on):\*\* `([^`]+)` · \w+: (.+)$", re.M)


def excerpts(md: str) -> list:
    """(END text, AP text) of each worked example, in the order of parse_guideline_examples."""
    sec = md[re.search(r"^## 11\.", md, re.M).start():re.search(r"^## 12\.", md, re.M).start()]
    out, pos, last = [], 0, ("", "")
    for m in DECISION.finditer(sec):
        chunk = sec[pos:m.start()]; pos = m.end()
        quote = "\n".join(l[1:].strip() for l in chunk.split("\n") if l.startswith(">"))
        if quote.strip():
            end = re.search(r"\*\*END:\*\*(.*?)(?=\*\*AP:\*\*|\Z)", quote, re.S)
            ap = re.search(r"\*\*AP:\*\*(.*)", quote, re.S)
            last = ((end.group(1) if end else "").strip(), (ap.group(1) if ap else "").strip())
        out.append(last)  # sub-examples without their own quote reuse the previous one
    return out


def main():
    md = GUIDE.read_text(encoding="utf-8")
    gold = parse_guideline_examples(md)
    texts = excerpts(md)
    assert len(gold) == len(texts), (len(gold), len(texts))
    pairs = []
    orig_read = rules.read
    for (title, ann_gold, _, _), (end, ap) in zip(gold, texts):
        doc = {"END": f"Informe\n{end}\nProcedimientos\n", "AP": f"Diagnóstico\n{ap}\n" if ap else ""}
        rules.read = lambda rid, kind, d=doc: d[kind]
        pred, _ = rules.build("example")
        pairs.append((title.split(" ")[0] + (" " + title.split(" / ")[1][:14] if " / " in title else ""), ann_gold, pred))
    rules.read = orig_read
    print(f"B0-rules v1 vs guideline §11 gold ({len(pairs)} worked examples, excerpts)\n")
    score_cases(pairs)


if __name__ == "__main__":
    main()
