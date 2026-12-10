#!/usr/bin/env python3
"""Schema sufficiency check for the POLIPO-ES v1.6 annotation scheme.

Answers, before any human annotation, whether the v1.6 entities and relations carry
enough information to decide 3y vs 10y_or_screening:

1. Coverage: every hospital decision reason (corpus.csv `motivo`) is mapped to the
   schema elements that express it.
2. Feasibility: a deliberately crude pattern extractor approximates the schema's
   entities and relations from the raw text, the guideline §9 rules are applied, and the
   result is compared with the hospital label over the whole corpus. Disagreements are
   listed by record ID so they can be sorted into extractor errors, hospital-sheet issues
   and schema gaps. This is not a bound on a trained extractor; it is also the case-level
   baseline (no lesion-jar or lesion-size links) to report against the full pipeline.

Standard library only; prints counts and record IDs, never report text.
Usage: python3 preannotation/schema_sufficiency_check_v1_6.py [--corpus Datos/corpus]
"""
import argparse, collections, csv, pathlib, re

NUM = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "tras": 3, "cuatro": 4, "cinco": 5,
       "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10}
REASONS = [
    ("three or more adenomas", r"\b([3-9]|TRES|CUATRO|CINCO)\s+ADENOMA", "COUNT + LESION + HISTOLOGY_ADENOMATOUS (+ LIKELY_SAME_LESION)"),
    ("villous component", r"VELLOS", "HISTOLOGY_ADENOMATOUS villous=yes"),
    ("high-grade dysplasia", r"ALTO GRADO", "DYSPLASIA grade=high"),
    ("carcinoma", r"CARCINOMA", "HISTOLOGY_CANCER depth"),
    ("serrated / hyperplastic", r"SERRAD|HIPERPL", "HISTOLOGY_SERRATED + SIZE (+ DYSPLASIA)"),
    ("adenoma >= 10 mm", r"\d+\s*(MM|CM)", "HISTOLOGY_ADENOMATOUS + SIZE + HAS_SIZE"),
    ("no advanced lesion", r"NO PRESENTA LESI|NO LESI", "no criterion met (guideline §9.1 step 7)"),
    ("lesion not resected", r"NO SE RESECA", "RETRIEVAL_STATUS not_resected"),
    ("poor preparation", r"PREPARACI", "does not change the label (guideline §9.1)"),
]


def text(corpus, rid, kind):
    p = corpus / kind / f"{rid}-{kind}.txt"
    return re.sub(r"\s+", " ", p.read_text(encoding="utf-8")) if p.exists() else ""


def n_of(w):
    w = w.lower()
    return int(w) if w.isdigit() else NUM.get(w, 1)


def extract(corpus, rid):
    e = text(corpus, rid, "END"); i = e.find("Informe"); j = e.find("Procedimientos")
    body = e[i:j if j > i else None]
    a = text(corpus, rid, "AP").upper(); k = a.find("DIAGN"); dx = a[k:] if k >= 0 else ""
    sizes = []
    for m in re.finditer(r"(menores? de|no mayores? de|<)?\s*(\d+(?:[.,]\d+)?)(?:\s*(?:-|y|a)\s*(\d+(?:[.,]\d+)?))?\s*(mm|cm)\b", body, re.I):
        pre = body[max(0, m.start() - 6):m.start()].lower()
        if m.group(4).lower() == "cm" and re.search(r"\ba\s*(unos)?\s*$", pre):
            continue
        v = float((m.group(3) or m.group(2)).replace(",", ".")) * (10 if m.group(4).lower() == "cm" else 1)
        if m.group(1) and "no" not in m.group(1).lower():
            v -= 0.1
        if v <= 80:
            sizes.append(v)
    polyps = sum(n_of(m.group(1)) for m in re.finditer(
        r"\b(\d+|un|una|dos|tres|tras|cuatro|cinco|seis)\s+(?:p[oó]lipos?|formaci[oó]n(?:es)? polipoide|lesi[oó]n(?:es)?)", body, re.I))
    if polyps == 0:
        polyps = len(re.findall(r"p[oó]lipo\b|lesi[oó]n (?:s[eé]sil|plana|pediculada)", body, re.I))
    lost = re.findall(r"([^.]*)(?:no se (?:consigue |logra )?recupera|sin (?:poder )?recuperar|no es posible recuperar|recuperado: no)", body, re.I)
    ad = bool(re.search(r"ADENOMAS? (TUBULAR|TUBULOVELLOS|VELLOS)", dx))
    return dict(
        big=max(sizes, default=0) >= 10, polyps=polyps,
        lost_ge10=any(any(float(x) >= 10 for x in re.findall(r"(\d+)\s*mm", s)) for s in lost),
        lost_small=sum(1 for s in lost if not re.search(r"recto|sigma", s, re.I)
                       and not any(float(x) >= 10 for x in re.findall(r"(\d+)\s*mm", s))),
        ad=ad, vill="VELLOS" in dx, hgd="ALTO GRADO" in dx, intram="INTRAMUCOS" in dx,
        serr=bool(re.search(r"SERRAD|HIPERPL", dx)), serr_dys=bool(re.search(r"SERRAD[^.]{0,60}CON (FOCAL )?DISPLASIA", dx)),
        ap_counts=sum(n_of(m.group(1)) for m in re.finditer(r"\b(\d+|DOS|TRES|CUATRO|CINCO)\s+ADENOMAS", dx)),
        ad_jars=len(re.findall(r"ADENOMA (?:TUBULAR|TUBULOVELLOS|VELLOS)", dx)))


def decide(f):
    if f["intram"] or f["vill"] or f["hgd"] or f["serr_dys"] or f["lost_ge10"]:
        return "3 AÑOS"
    if (f["ad"] or f["serr"]) and f["big"]:
        return "3 AÑOS"
    if f["ad"]:
        n = f["ap_counts"] or (f["polyps"] if not f["serr"] else f["ad_jars"])
        if max(n, f["ad_jars"]) + f["lost_small"] >= 3:
            return "3 AÑOS"
    return "NINGUNO"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=pathlib.Path, default=pathlib.Path("Datos/corpus"))
    a = ap.parse_args()
    rows = {r["record_id"]: r for r in csv.DictReader(open(a.corpus / "corpus.csv", encoding="utf-8"))}
    print("1. Coverage of hospital reasons")
    cover, uncovered = collections.Counter(), collections.Counter()
    for r in rows.values():
        m = (r["motivo"] or "").upper()
        hits = [n for n, p, _ in REASONS if re.search(p, m)]
        for h in hits:
            cover[(r["label"], h)] += 1
        if not hits:
            uncovered[(r["label"], m[:70])] += 1
    for n, _, schema in REASONS:
        print(f"   {n:<26} 3 AÑOS {cover[('3 AÑOS', n)]:>4}  NINGUNO {cover[('NINGUNO', n)]:>4}  -> {schema}")
    print(f"   reasons without a schema element: {sum(uncovered.values())}")
    print("\n2. Crude extractor + guideline §9 rules vs hospital label")
    conf, errs = collections.Counter(), collections.defaultdict(list)
    for rid, r in rows.items():
        pred = decide(extract(a.corpus, rid)); conf[(r["label"], pred)] += 1
        if pred != r["label"]:
            errs[(r["label"], pred)].append(rid)
    tp, fn, fp = conf[("3 AÑOS", "3 AÑOS")], conf[("3 AÑOS", "NINGUNO")], conf[("NINGUNO", "3 AÑOS")]
    print(f"   N={len(rows)}  accuracy {(tp + conf[('NINGUNO', 'NINGUNO')]) / len(rows):.1%}  "
          f"sensitivity(3y) {tp / (tp + fn):.1%}  precision(3y) {tp / (tp + fp):.1%}")
    for k, v in errs.items():
        print(f"   hospital {k[0]}, predicted {k[1]}: {len(v)}  {sorted(v)}")


if __name__ == "__main__":
    main()
