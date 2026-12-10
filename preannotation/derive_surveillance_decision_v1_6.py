#!/usr/bin/env python3
"""Derive the surveillance decision from a POLIPO-ES v1.6 annotation.

Implements the decision procedure of the annotation guideline v1.6 (§9), using the
entities, attributes and relations of §5–§6 and the source-priority rules of §8:

* lesions are counted, sized and located from the END (§8.1, §8.2);
* histology comes from the AP, jar by jar (§8.3);
* lesions without histology follow §9.2; carcinoma follows §9.3;
* exam quality never changes the label (§9.1).

The output is the ``interval_label`` (``3y``, ``10y_or_screening``,
``special_review_required``, ``cannot_determine``), the triggers that justify it (§13)
and the flags the rules imply (§4.3). It is a decision aid for checking annotations,
not a clinical tool.

Input formats
-------------
* ``--label-studio EXPORT.json``: a Label Studio JSON export made with the v1.6
  configuration (``preannotation/label_studio_v1_6/label_config.xml``).
* ``--guideline-selftest GUIDE.md``: reads the worked examples of the guideline (§11),
  derives each decision and compares it with the decision written in the guideline.

Only standard-library Python is used. No clinical text is printed unless ``--verbose``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ADENOMA, SERRATED, CANCER, NON_NEO = ("HISTOLOGY_ADENOMATOUS", "HISTOLOGY_SERRATED",
                                     "HISTOLOGY_CANCER", "HISTOLOGY_NON_NEOPLASTIC")
HISTOLOGY = {ADENOMA, SERRATED, CANCER, NON_NEO}
NUMBER_WORDS = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "tras": 3, "cuatro": 4,
                "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10}
RECTOSIGMA = re.compile(r"\b(recto|sigma|rectosigma|sigmoide[ao]?)\b", re.I)
SEGMENT = re.compile(r"\b(colon|ciego|ascendente|transverso|descendente|ángulo|angulo|válvula|"
                     r"valvula|recto|sigma|rectosigma|sigmoide)\b", re.I)


# --------------------------------------------------------------------------- model
@dataclass
class Span:
    id: str
    label: str
    text: str
    doc: str = ""                       # END or AP, when known
    attrs: dict = field(default_factory=dict)


@dataclass
class Annotation:
    spans: dict                          # id -> Span
    relations: list                      # (source_id, relation, target_id)

    def targets(self, src: str, rel: str) -> list:
        return [self.spans[t] for s, r, t in self.relations if s == src and r == rel and t in self.spans]

    def sources(self, tgt: str, rel: str) -> list:
        return [self.spans[s] for s, r, t in self.relations if t == tgt and r == rel and s in self.spans]


# --------------------------------------------------------------------------- parsers
def parse_count(text: str) -> int | None:
    t = text.lower()
    m = re.search(r"\d+", t)
    if m:
        return int(m.group())
    for word, n in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", t):
            return n
    return None


def parse_size(text: str) -> tuple[float | None, bool]:
    """Return (size in mm used for the 10 mm threshold, uncertain_threshold).

    Ranges take their upper bound; a range spanning 10 mm is uncertain (§8.2).
    "menores de N" means below N; "no mayores de N" means at most N.
    """
    t = text.lower().replace(",", ".")
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
    if not nums:
        return None, False
    factor = 10.0 if re.search(r"\bcm\b", t) else 1.0
    nums = [n * factor for n in nums]
    if re.search(r"\b(menor|menores|inferior|inferiores)\b", t) and "no " not in t:
        return max(nums) - 0.1, False
    lo, hi = min(nums), max(nums)
    return hi, (lo < 10 <= hi and lo != hi)


def location_class(texts: list[str]) -> str:
    """'rs' (rectosigma), 'other' (named segment outside it) or 'unknown' (§8.4)."""
    if any(RECTOSIGMA.search(t) for t in texts):
        return "rs"
    if any(SEGMENT.search(t) for t in texts):
        return "other"
    return "unknown"


# --------------------------------------------------------------------------- decision
@dataclass
class Result:
    interval_label: str
    triggers: list
    flags: list


def derive(ann: Annotation, unreadable: bool = False, out_of_scope: bool = False) -> Result:
    if unreadable:
        return Result("cannot_determine", ["INSUFFICIENT_UNREADABLE"], [])
    if out_of_scope:
        return Result("special_review_required", ["REVIEW_OUT_OF_SCOPE"], [])
    S = ann.spans
    flags, triggers, review = set(), [], []

    # --- jars and their histology (§8.3)
    jars = {s.id: s for s in S.values() if s.label == "AP_SAMPLE_LABEL"}
    hist_by_jar = {j: ann.targets(j, "SAMPLE_HAS_HISTOLOGY") for j in jars}
    loose_hist = [s for s in S.values() if s.label in HISTOLOGY
                  and not any(s in h for h in hist_by_jar.values())]
    single_jar = not jars and bool(loose_hist)

    def dysplasia_of(h: Span) -> list:
        return [d for d in ann.targets(h.id, "HISTOLOGY_HAS_DYSPLASIA")
                if d.attrs.get("polarity", "affirmed") != "negated"]

    # --- carcinoma (§9.3)
    for h in (s for s in S.values() if s.label == CANCER):
        depth = h.attrs.get("depth", "unspecified")
        if depth == "intramucosal":
            triggers.append("SURVEILLANCE_INTRAMUCOSAL_CARCINOMA")
        else:
            review.append("REVIEW_CARCINOMA_NOT_INTRAMUCOSAL")
    if review:
        return Result("special_review_required", sorted(set(review)), sorted(flags))

    lesions = [s for s in S.values() if s.label == "LESION"]
    if not lesions and not (single_jar or jars):
        return Result("10y_or_screening", ["NO_POLYP_NORMAL_END"], [])

    adenoma_count = 0
    adenoma_seen = serrated_seen = False
    lost_unknown_location = 0

    for les in lesions:
        n = max([parse_count(c.text) or 1 for c in ann.targets(les.id, "HAS_COUNT")], default=1)
        sizes = [parse_size(z.text) for z in ann.targets(les.id, "HAS_SIZE")]
        if any(u for _, u in sizes):
            flags.add("uncertain_size_threshold")
        size = max((v for v, _ in sizes if v is not None), default=None)
        loc = location_class([l.text for l in ann.targets(les.id, "HAS_LOCATION")])
        retr = [r.attrs.get("value", "") for r in ann.targets(les.id, "HAS_RETRIEVAL")]
        status = "not_resected" if "not_resected" in retr else "not_recovered" if "not_recovered" in retr else "recovered"

        linked = [j.id for j in ann.targets(les.id, "LIKELY_SAME_LESION")]
        if status == "recovered":
            if linked:
                hist = [h for j in linked for h in hist_by_jar.get(j, [])]
            elif single_jar:
                hist = loose_hist
            elif len(jars) > 1:
                hist = []
                flags.add("uncertain_lesion_sample_assignment")
            elif len(jars) == 1:
                hist = next(iter(hist_by_jar.values()))
            else:
                hist = []
        else:
            hist = []

        # --- lesions without histology (§9.2)
        if not hist:
            if status == "not_resected":
                continue
            if status == "not_recovered":
                if size is not None and size >= 10:
                    triggers.append("SURVEILLANCE_NON_RETRIEVED_GE10")
                elif loc == "rs":
                    continue
                elif loc == "unknown":
                    lost_unknown_location += n
                else:
                    adenoma_count += n
                    adenoma_seen = True
                continue
            flags.add("uncertain_histology")
            continue

        kinds = {h.label for h in hist}
        if kinds <= {NON_NEO}:
            continue
        if ADENOMA in kinds:
            adenoma_seen = True
            ads = [h for h in hist if h.label == ADENOMA]
            if kinds - {ADENOMA, CANCER}:
                # mixed jar: use the counts written in the diagnosis, if any (§8.3)
                counts = [parse_count(c.text) for h in ads for c in ann.targets(h.id, "HAS_COUNT")]
                if counts and all(counts):
                    adenoma_count += sum(counts) if not linked or len(linked) == 1 else n
                else:
                    flags.add("uncertain_count_threshold")
                    adenoma_count += 1
            else:
                adenoma_count += n
            if size is None:
                ap_sizes = [parse_size(z.text)[0] for h in ads for z in ann.targets(h.id, "HAS_SIZE")]
                size = max((v for v in ap_sizes if v is not None), default=None)
            if size is not None and size >= 10:
                triggers.append("SURVEILLANCE_ADENOMA_SIZE_GE10")
            if any(h.attrs.get("villous") == "yes" for h in ads):
                triggers.append("SURVEILLANCE_ADENOMA_VILLOUS")
            grades = [d.attrs.get("grade") for h in ads for d in dysplasia_of(h)]
            if "high" in grades:
                triggers.append("SURVEILLANCE_ADENOMA_HIGH_GRADE_DYSPLASIA")
            if not grades:
                flags.add("dysplasia_not_explicit_minor")
        if SERRATED in kinds:
            serrated_seen = True
            sers = [h for h in hist if h.label == SERRATED]
            if any(dysplasia_of(h) for h in sers):
                triggers.append("SURVEILLANCE_SERRATED_WITH_DYSPLASIA")
            only_serrated_here = kinds <= {SERRATED, NON_NEO}
            if size is not None and size >= 10 and only_serrated_here:
                triggers.append("SURVEILLANCE_SERRATED_SIZE_GE10")

    if adenoma_count >= 3:
        triggers.append("SURVEILLANCE_ADENOMA_COUNT_GE3")
    elif lost_unknown_location and adenoma_count + lost_unknown_location >= 3:
        return Result("special_review_required", ["REVIEW_OUT_OF_SCOPE"], sorted(flags))

    triggers = list(dict.fromkeys(triggers))
    if triggers:
        return Result("3y", triggers, sorted(flags))
    if adenoma_seen:
        return Result("10y_or_screening", ["NO_SURVEILLANCE_1_2_NONADVANCED_ADENOMAS"], sorted(flags))
    if serrated_seen:
        return Result("10y_or_screening", ["NO_SURVEILLANCE_NONADVANCED_SERRATED"], sorted(flags))
    if "uncertain_histology" in flags:
        return Result("cannot_determine", ["INSUFFICIENT_HISTOLOGY_UNAVAILABLE"], sorted(flags))
    return Result("10y_or_screening", ["NO_SURVEILLANCE_NO_COUNTABLE_LESION"], sorted(flags))


# --------------------------------------------------------------------------- attribute check
REQUIRED_ATTR = {"RETRIEVAL_STATUS": "value", "HISTOLOGY_ADENOMATOUS": "villous",
                 "HISTOLOGY_CANCER": "depth", "DYSPLASIA": "grade"}


def missing_attributes(ann: Annotation) -> list:
    """Spans whose entity needs an attribute that was left empty (Label Studio cannot
    enforce these per entity, so they are checked here)."""
    out = []
    for s in ann.spans.values():
        need = REQUIRED_ATTR.get(s.label)
        if need and not s.attrs.get(need) and not (s.label == "DYSPLASIA" and s.attrs.get("polarity") == "negated"):
            out.append(f"{s.label}:{need}")
    return out


# --------------------------------------------------------------------------- Label Studio
ATTRS = ("value", "villous", "depth", "grade", "polarity")


def from_label_studio(task: dict) -> tuple[Annotation, dict]:
    ann_list = task.get("annotations") or task.get("predictions") or []
    results = ann_list[0].get("result", []) if ann_list else []
    spans, rels, case = {}, [], {}
    for r in results:
        if r.get("type") == "labels":
            v = r["value"]
            spans[r["id"]] = Span(r["id"], v["labels"][0], v.get("text", ""))
    for r in results:
        if r.get("type") == "choices" and r.get("id") in spans and r.get("from_name") in ATTRS:
            spans[r["id"]].attrs[r["from_name"]] = r["value"]["choices"][0]
        elif r.get("type") == "choices" and r.get("from_name") in ("interval_label", "special_case_flags"):
            case[r["from_name"]] = r["value"]["choices"]
        elif r.get("type") == "relation":
            rels.append((r["from_id"], (r.get("labels") or [""])[0], r["to_id"]))
    return Annotation(spans, rels), case


# --------------------------------------------------------------------------- guideline self-test
def parse_guideline_examples(md: str) -> list[tuple[str, Annotation, str, list]]:
    """Rebuild the annotation of each worked example (§11) from its tables."""
    start = re.search(r"^## 11\.", md, re.M).start()
    end = re.search(r"^## 12\.", md, re.M).start()
    sec = md[start:end]
    decision_re = re.compile(r"^\*\*Decisi(?:ón|on):\*\* `([^`]+)` · \w+: (.+)$", re.M)
    out, title = [], ""
    # split into chunks that end with a decision line
    pos = 0
    for m in decision_re.finditer(sec):
        chunk = sec[pos:m.start()]
        pos = m.end()
        heads = re.findall(r"^###\s+(\S+ .+)$|^\*\*([^*]+)\*\*$", chunk, re.M)
        for h3, sub in heads:
            if h3:
                title = h3
            elif sub and sub not in ("Texto del informe", "Report text", "Spans", "Relaciones", "Relations",
                                     "Comentario", "Comment"):
                title = title.split(" / ")[0] + " / " + sub
        ann = _tables_to_annotation(chunk)
        expected = m.group(1)
        exp_trig = re.findall(r"`([A-Z0-9_]+)`", m.group(2))
        out.append((title, ann, expected, exp_trig))
    return out


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _plain(cell: str) -> str:
    m = re.search(r"`([^`]+)`", cell)
    return m.group(1) if m else cell.strip()


def _tables_to_annotation(chunk: str) -> Annotation:
    spans, rels = {}, []
    lines = chunk.split("\n")
    mode = None
    lesion_of, jar_of, doc = {}, {}, ""
    for ln in lines:
        if ln.startswith("**Spans**"):
            mode = "spans"; continue
        if ln.startswith(("**Relaciones**", "**Relations**")):
            mode = "rels"; continue
        if not ln.startswith("| ") or ln.startswith(("| Informe", "| Report", "| Origen", "| Source")):
            continue
        c = _cells(ln)
        if mode == "spans" and len(c) == 5:
            doc = c[0] or doc
            sid = f"s{len(spans)}"
            attrs = dict(re.findall(r"(\w+) = (\w+)", c[4]))
            sp = Span(sid, _plain(c[3]), _plain(c[2]), doc, attrs)
            spans[sid] = sp
            owner = c[1]
            jar_of[sid] = re.search(r"(?:bote|jar) ([A-Z])", owner).group(1) if re.search(r"(?:bote|jar) ([A-Z])", owner) else None
            if sp.label == "LESION":
                lesion_of[int(re.search(r"\d", owner).group())] = sid
        elif mode == "rels" and len(c) == 3:
            src = _resolve(c[0], spans, lesion_of, jar_of, None)
            src_jar = jar_of.get(src) if src else None
            tgt = _resolve(c[2], spans, lesion_of, jar_of, src_jar)
            if src and tgt:
                rels.append((src, _plain(c[1]), tgt))
    return Annotation(spans, rels)


def _resolve(cell: str, spans, lesion_of, jar_of, prefer_jar):
    m = re.match(r"(?:lesión|lesion) (\d)", cell)
    if m:
        return lesion_of.get(int(m.group(1)))
    m = re.match(r"(?:bote|jar) ([A-Z])\b", cell)
    if m:
        return next((i for i, s in spans.items() if s.label == "AP_SAMPLE_LABEL" and s.text == m.group(1)), None)
    text = _plain(cell)
    jar = re.search(r"\((?:bote|jar) ([A-Z])\)", cell)
    want = jar.group(1) if jar else prefer_jar
    cands = [i for i, s in spans.items() if s.text == text]
    if want:
        cands = [i for i in cands if jar_of.get(i) == want] or cands
    return cands[0] if cands else None


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--label-studio", type=Path, help="Label Studio JSON export (v1.6 configuration)")
    g.add_argument("--guideline-selftest", type=Path, help="guideline .md whose §11 examples are checked")
    ap.add_argument("--out", type=Path, help="JSONL output for --label-studio (default: stdout)")
    ap.add_argument("--verbose", action="store_true", help="print span texts in the self-test")
    a = ap.parse_args(argv)

    if a.guideline_selftest:
        ok = 0
        examples = parse_guideline_examples(a.guideline_selftest.read_text(encoding="utf-8"))
        for title, ann, exp, exp_trig in examples:
            r = derive(ann)
            good = r.interval_label == exp and sorted(r.triggers) == sorted(exp_trig)
            ok += good
            print(f"{'OK  ' if good else 'FAIL'} {title[:60]:<60} expected {exp} {exp_trig}"
                  + ("" if good else f" | got {r.interval_label} {r.triggers} flags={r.flags}"))
        print(f"\n{ok}/{len(examples)} worked examples reproduced")
        return 0 if ok == len(examples) else 1

    tasks = json.loads(a.label_studio.read_text(encoding="utf-8"))
    out = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    for t in tasks:
        ann, case = from_label_studio(t)
        r = derive(ann)
        rec = {"record_id": (t.get("data") or {}).get("record_id"), "derived_interval_label": r.interval_label,
               "derived_triggers": r.triggers, "derived_flags": r.flags,
               "annotated_interval_label": (case.get("interval_label") or [None])[0],
               "annotated_flags": case.get("special_case_flags", [])}
        rec["agrees"] = rec["annotated_interval_label"] in (None, r.interval_label)
        rec["missing_attributes"] = missing_attributes(ann)
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
