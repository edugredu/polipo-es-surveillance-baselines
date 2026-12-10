#!/usr/bin/env python3
"""B0-rules: rule-based extraction of the v1.6 schema + the guideline §9 decision engine.

Architecture of rule/NLP surveillance systems (Harkema 2011; Imler 2014; Karwa 2020;
Peterson 2021; Zecevic 2026; Rao 2026): extract lesion- and specimen-level variables, link them,
then apply the guideline deterministically. Modules:

1. Sectioning (Harkema 2011): END `Informe` (findings), AP `Diagnóstico` and `Descripción
   Macroscópica`.
2. END lesion segments: sentences are grouped so that every lesion mention keeps the sentences
   that follow it (resection, retrieval, jar), since loss is often reported in a later sentence
   (guideline §9.2). Itemising header sentences ("se resecan los siguientes pólipos:") are
   dropped when the items follow.
3. Negation and scope (ConText-style, Harkema 2011): lesion mentions after "no se observan",
   "sin" ... are ignored unless a terminator ("salvo", "excepto", "pero") intervenes; "SIN
   DISPLASIA" is a negated dysplasia; "SIN EVIDENCIA DE LESIÓN ADENOMATOSA" is non-neoplastic.
4. Attributes by regular expressions (Harkema 2011; Imler 2015): sizes with typos, ranges,
   lists and comparators, distances excluded; counts in words or digits; Paris morphology;
   location; retrieval status; AP histology, villous component, dysplasia grade, carcinoma depth,
   counts.
5. Lesion-jar linking (Peterson 2021): END jar references (`bote 2`, `(A)`, `F1`, `A:`), then
   location, then order when the numbers match; an unlinkable lesion is linked to all unclaimed
   jars (errs towards surveillance); a jar with no END lesion gets one placeholder lesion.
6. Decision: the unmodified `derive()` of `preannotation/derive_surveillance_decision_v1_6.py`
   (guideline §8-§9), as in Karwa 2020, Zecevic 2026 and Rao 2026.

Standard library only. Writes record_id, prediction, triggers and flags; never report text.
Usage: python3 systems/B0_rules/rules.py [--out systems/B0_rules/predictions/rules_vN.csv] [--final]
       (train cases only unless --final: the test split is predicted once, after freezing)
       python3 systems/B0_rules/rules.py --show IA-xx-yy   (prints the extracted schema: local
       debugging on train cases only; prints short spans of report text)
"""
from __future__ import annotations

import argparse, csv, pathlib, re, sys, unicodedata

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "preannotation"))
from derive_surveillance_decision_v1_6 import Annotation, Span, derive  # noqa: E402

CORPUS = ROOT / "Datos/corpus"
NUM = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "tras": 3, "cuatro": 4, "cinco": 5,
       "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
       "ambos": 2, "ambas": 2, "varios": 2, "varias": 2, "multiples": 3}
NUMW = r"(\d{1,2}|un|una|uno|dos|tres|tras|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|ambos|ambas|varios|varias|multiples)"


def fold(s: str) -> str:
    """Lower case without accents (matching only; offsets are not needed)."""
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def read(rid: str, kind: str) -> str:
    p = CORPUS / kind / f"{rid}-{kind}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else ""


# ----------------------------------------------------------------------------- 1. sectioning
def section(text: str, start: str, ends: tuple) -> str:
    f = fold(text)
    i = f.find(start)
    if i < 0:
        return ""
    j = min([k for k in (f.find(e, i + len(start)) for e in ends) if k > 0], default=len(text))
    return text[i + len(start):j]


# ----------------------------------------------------------------------------- 2-4. END
LESION_HEAD = re.compile(r"\b(p[oó]lipos?|polipo|lesi[oó]n(?:es)?|formaci[oó]n(?:es)? polipoide[ao]?s?|"
                         r"lst(?:-\w+)?|adenomas?)\b", re.I)
MORPH = re.compile(r"(\b(s[eé]sil(?:es)?|sesil(?:es)?|(?:semi)?pediculad[oa]s?|plan[oa]s?(?: elevad[oa]s?)?)\b|"
                   r"\(?\b0?-?(?:I[sp]|Isp|IIa|IIb|IIc)\b\)?)", re.I)
NOT_POLYP = re.compile(r"angiodisplas|divert[ií]cul|hemorroid|fisura|[uú]lcera|estenosis|vascular|"
                       r"papilas? anal|cicatriz|tatuaje|lipoma|melanosis", re.I)
NEG_TRIGGER = re.compile(r"\b(descart\w*|no se (?:observan?|detectan?|aprecian?|visualizan?|objetivan?|identifican?|evidencian?|"
                         r"encuentran?|ven)|no (?:se )?evidencio|no hay|sin (?:objetivar|evidenciar|observar|apreciar|"
                         r"otr[oa]s|lesiones|p[oó]lipos|hallazgos|alteraciones)|ausencia de|libre de)\b", re.I)
NEG_END = re.compile(r"\b(salvo|excepto|pero|aunque|sino|a excepci[oó]n)\b", re.I)
SIZE = re.compile(r"(?P<cmp>menor(?:es)? de|no mayor(?:es)? de|inferior(?:es)? a|<|>|mayor(?:es)? de)?\s*"
                  r"(?P<a>\d+(?:[.,]\d+)?)(?P<rest>(?:\s*(?:,|-|y|a|o)\s*\d+(?:[.,]\d+)?)*)\s*"
                  r"(?P<u>mm+s?|mil[ií]metros|cm|cms|cent[ií]metros)\b\.?", re.I)
DIST_BEFORE = re.compile(r"(\ba|\bunos|aprox\.?|aproximadamente|entre)\s*$", re.I)
DIST_AFTER = re.compile(r"^\W{0,3}(del?|en)\s+(margen|retirada|m\.?a\.?|ano|la arcada)", re.I)
JAR_REF = re.compile(r"\b(?:bote|frasco|muestra|recipiente)\s*(?:n[ºo°]\s*)?(\d{1,2}|[a-h])\b|\(\s*([a-h]|f\d)\s*\)|"
                     r"\bf(\d)\b", re.I)
JAR_PREFIX = re.compile(r"^\s*([A-H])\s*[:\.\)]\s+")
NOT_RECOVERED = re.compile(r"no se (?:consigue |logra |pudo |puede |ha podido )?recupera|sin (?:poder )?recuperar|"
                           r"no (?:es|fue) posible (?:su )?recupera|no recuperad|recuperado:\s*n\b|se pierde|perdid[oa]|"
                           r"no se consigue su recuperaci|no se recuper", re.I)
NOT_RESECTED = re.compile(r"no se (?:resecan?|extirpan?|realiza (?:la )?(?:resecci|polipectom))|se resecar[aá]|"
                          r"resecci[oó]n (?:diferida|en (?:un )?segundo tiempo)|se (?:deja|remite|deriva|cita) (?:para|a) "
                          r"(?:resecci|rme|dse|cirug)|pendiente de resecci|no resecad|"
                          r"en (?:la )?pr[oó]xima exploraci|que no se realiza|no se realiza|se deja in situ|en un segundo tiempo", re.I)
RESECTED = re.compile(r"\b(rese[cq]|extirp|polipectom|asa|biops|se recupera|recuperad)", re.I)
SEGMENTS = [("ciego", r"ciego|cecal|fondo cecal|v[aá]lvula ileocecal|apendicular"),
            ("ascendente", r"ascendente"), ("hepatico", r"[aá]ngulo hep[aá]tico"),
            ("transverso", r"transverso"), ("esplenico", r"[aá]ngulo espl[eé]nico"),
            ("descendente", r"descendente"), ("sigma", r"sigma|sigmoide[ao]?|rectosigm"),
            ("recto", r"\brecto\b|ampolla rectal|rectal"),
            ("derecho", r"colon derecho|\bcd\b|hemicolon derecho"),
            ("izquierdo", r"colon izquierdo|\bci\b|hemicolon izquierdo")]
REGION = {"derecho": {"ciego", "ascendente", "hepatico", "derecho"},
          "izquierdo": {"esplenico", "descendente", "sigma", "izquierdo"}}


def locations(text: str) -> set:
    return {name for name, pat in SEGMENTS if re.search(pat, text, re.I)}


def loc_compatible(a: set, b: set) -> bool:
    if not a or not b:
        return False
    if a & b:
        return True
    for region, members in REGION.items():
        if (region in a and b & members) or (region in b and a & members):
            return True
    return False


def sentences(body: str) -> list:
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"(?i)\b(aprox|aproximadamente|aprox)\.\s*", "aprox ", body)
    body = re.sub(r"(?i)\b(p[oó]lipo)\s*:\s*(\d)", r"\n\1 \2:", body)  # structured "POLIPO: 1"
    parts = re.split(r"\n+|(?<=[.;])\s+(?=[A-ZÁÉÍÓÚÑ\-•*])|\s+-\s+|^\s*-\s*|(?<=:)\s+-\s*", body, flags=re.M)
    return [p.strip(" -•*") for p in parts if p and p.strip(" -•*.")]


def lesion_mentions(s: str) -> list:
    """Positions of non-negated lesion heads in a sentence."""
    out = []
    for m in LESION_HEAD.finditer(s):
        before = s[:m.start()]
        neg = None
        for n in NEG_TRIGGER.finditer(before):
            neg = n
        if neg and not NEG_END.search(before[neg.end():]):
            continue
        out.append(m)
    return out


def is_lesion_sentence(s: str, in_list: bool) -> bool:
    if NOT_POLYP.search(s) and not re.search(r"p[oó]lipo", s, re.I):
        return False
    ms = lesion_mentions(s)
    if ms:
        if all(re.match(r"(?i)lesi", m.group(0)) for m in ms) and not (SIZE.search(s) or MORPH.search(s) or RESECTED.search(s)):
            return False
        return not re.fullmatch(r"(?i).*\blesiones? (?:vascular|ulcerad).*", s)
    return in_list and bool(MORPH.search(s) and SIZE.search(s))


def sizes_in(s: str) -> list:
    """SIZE span texts in a sentence; distances (a 25 cm del margen) are excluded."""
    out = []
    if NOT_POLYP.search(s) and not re.search(r"p[oó]lipo|lesi", s, re.I):
        return out
    for m in SIZE.finditer(s):
        unit = "cm" if m.group("u").lower().startswith("c") else "mm"
        pre, post = s[:m.start("a")], s[m.end():]
        if unit == "cm" and (DIST_BEFORE.search(pre) or DIST_AFTER.search(post) or re.search(r"\ba\s+$", pre)):
            continue
        if re.search(r"(?i)(tret|tiempo|retirada|min)\W*$", pre):
            continue
        nums = [m.group("a")] + re.findall(r"\d+(?:[.,]\d+)?", m.group("rest") or "")
        cmp_ = (m.group("cmp") or "").strip().lower()
        if cmp_ == "<" or cmp_.startswith(("menor", "inferior")):
            out.append(f"menores de {nums[-1]} {unit}")
        elif "-" in (m.group("rest") or "") and len(nums) == 2:
            out.append(f"{nums[0]}-{nums[1]} {unit}")
        else:
            out.extend(f"{n} {unit}" for n in nums)
    if re.search(r"(?i)milim[eé]tric", s) and not out:
        out.append("menores de 5 mm")
    return out


def count_in(s: str, n_sizes: int) -> int:
    f = fold(s)
    heads = 0
    for m in re.finditer(r"\b" + NUMW + r"\s+(?:\w+\s+)?(?:polipos?|lesiones|formaciones|adenomas|sesiles|pediculados|"
                         r"semipediculados|planos)\b", f):
        w = m.group(1)
        heads += int(w) if w.isdigit() else NUM.get(w, 1)
    m = re.search(r"un total de\s+\b" + NUMW, f)
    if m:
        heads = max(heads, int(m.group(1)) if m.group(1).isdigit() else NUM.get(m.group(1), 1))
    extra = len(re.findall(r"\b(?:y )?(?:otro|otra)\b", f))
    return max(heads if heads >= 2 else heads + extra, n_sizes, 1)


def jar_refs(seg: str) -> set:
    refs = set()
    m = JAR_PREFIX.match(seg)
    if m:
        refs.add(jar_index(m.group(1)))
    for m in JAR_REF.finditer(seg):
        refs.add(jar_index(next(g for g in m.groups() if g)))
    return {r for r in refs if r}


def jar_index(tok: str) -> int | None:
    tok = tok.strip().lower().lstrip("f")
    if tok.isdigit():
        return int(tok)
    return ord(tok) - ord("a") + 1 if len(tok) == 1 and "a" <= tok <= "h" else None


def end_lesions(end: str, has_ap: bool = True) -> list:
    body = section(end, "informe", ("procedimientos", "conclusiones"))
    sents = sentences(body)
    segs, cur, in_list, list_ctx = [], None, False, ""
    for s in sents:
        if is_lesion_sentence(s, in_list):
            cur = {"text": s, "header": s.rstrip().endswith(":") or bool(re.search(r"(?i)siguientes", s)),
                   "ctx": list_ctx}
            segs.append(cur)
            if cur["header"]:
                list_ctx = s
            in_list = in_list or cur["header"]
        elif cur is not None:
            if NOT_POLYP.search(s) and not RESECTED.search(s):
                cur = None
                continue
            cur["text"] += " " + s
        else:
            if s.rstrip().endswith(":"):
                in_list, list_ctx = True, s
    # drop itemising headers whose items follow
    out = []
    for k, sg in enumerate(segs):
        if sg["header"] and k + 1 < len(segs):
            continue
        out.append(sg)
    lesions = []
    for sg in out:
        t = sg["text"]
        per_loc = re.findall(r"(?i)(colon \w+|sigma|recto|ciego|transverso|ascendente|descendente|"
                             r"[aá]ngulo \w+)\s*\((\d)\)", t)
        if len(per_loc) >= 2:
            st = ("not_recovered" if NOT_RECOVERED.search(t) else "recovered")
            for loc, n in per_loc:
                lesions.append({"text": loc, "sizes": sizes_in(t), "count": int(n), "loc": locations(loc),
                                "jars": set(), "status": st})
            continue
        sz = sizes_in(t)
        n = count_in(t, len([z for z in sz if "-" not in z and "menores" not in z]))
        if re.search(r"(?i)recuperado:\s*n\b", t) or NOT_RECOVERED.search(t):
            status = "not_recovered"
        elif NOT_RESECTED.search(t) and not re.search(r"(?i)biops|(?<!no )se (?:reseca|extirpa)|(?<!no )se recupera", t):
            status = "not_resected"
        elif not has_ap and not RESECTED.search(t + " " + sg["ctx"]):
            status = "not_resected"  # END only: described, never removed
        else:
            status = "recovered"
        lesions.append({"text": t, "sizes": sz, "count": n, "loc": locations(t), "jars": jar_refs(t),
                        "status": status})
    return lesions


# ----------------------------------------------------------------------------- 4. AP
UPPER_GI = re.compile(r"est[oó]mago|g[aá]stric|duoden|es[oó]fag|antro|cardias|bulbo|[ií]leon|ileal", re.I)
INLINE_JAR = re.compile(r"(?<=[.:\s])([A-H])\s*\)\s*(?=\()")
JAR_LINE = re.compile(r"^\s*([A-H]|\d{1,2})\s*(?:[\.\)\-:]|\s(?=\())\s*", re.M)
ADENOMA = re.compile(r"\b(?:(?P<n>\d+|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez)\s+)?adenomas?\b"
                     r"(?![\w\s]{0,4}serrad)(?:\s+(?P<t>tubulo[\s-]?vellosos?|tubulares?|vellosos?|tubulovellosos?))?", re.I)
SERRATED = re.compile(r"\b(?:(?P<n>\d+|dos|tres|cuatro|cinco)\s+)?(?:(?:p[oó]lipos?|lesi[oó]n(?:es)?|adenomas?)\s+serrad\w*|"
                      r"p[oó]lipos?\s+hiperpl[aá]sicos?|hiperpl[aá]sicos?|serrad[oa]s?\s+s[eé]sil\w*|"
                      r"adenomas?\s+serrad\w*(?:\s+tradicional)?)", re.I)
CANCER = re.compile(r"\b(adeno)?carcinoma\b[^.]{0,60}", re.I)
NON_NEO = re.compile(r"sin evidencia de (?:lesi[oó]n )?(?:adenoma|neoplas|displas)\w*|mucosa (?:col[oó]nica |de intestino "
                     r"grueso |rectal )?(?:sin alteraciones|normal|con cambios|con hiperplasia)|inflamatori|linfoide|"
                     r"lipoma|leiomioma|mioglandular|pseudop[oó]lipo|hamartom|juvenil|colitis|prolapso|xantoma|"
                     r"sin alteraciones|sin lesiones|ulceraci|inespec[ií]fic|cambios reactivos", re.I)
NO_HIST = re.compile(r"no representativ|material fecal|insuficiente para|no se (?:recibe|identifica) (?:tejido|material)", re.I)
DYSPLASIA = re.compile(r"(?P<neg>sin(?: evidencia de)?|negativ[oa] para|no se observa)?\s*displasia\s*"
                       r"(?:focal\s*)?(?:epitelial\s*)?(?:de\s*)?(?P<g>alto|bajo)?\s*(?:grado)?|"
                       r"(?P<g2>alto|bajo) grado", re.I)
AP_COUNT = re.compile(r"\((?:x\s*)?(\d+)\)|\b(\d+|dos|tres|cuatro|cinco|seis)\s+(?:p[oó]lipos|fragmentos polipoides|lesiones)\b",
                      re.I)


def ap_jars(ap: str) -> list:
    dx = section(ap, "diagn", ("comentario", "nota:", "observaciones"))
    if not dx.strip():
        return []
    marks = sorted(list(JAR_LINE.finditer(dx)) + [m for m in INLINE_JAR.finditer(dx)
                                                   if not any(abs(m.start() - x.start()) < 3 for x in JAR_LINE.finditer(dx))],
                   key=lambda m: m.start())
    if len(marks) >= 2:
        chunks = [(jar_index(m.group(1)), dx[m.end():(marks[k + 1].start() if k + 1 < len(marks) else len(dx))])
                  for k, m in enumerate(marks)]
    else:
        chunks = [(None, dx)]
    jars = []
    for idx, t in chunks:
        head = t.split(")")[0] if t.lstrip().startswith("(") else t[:60]
        if UPPER_GI.search(head) and not re.search(r"colon|recto|sigma|ciego|transverso", head, re.I):
            continue
        jars.append({"idx": idx, "text": t, "loc": locations(head)})
    return jars


def ap_histology(t: str) -> list:
    """List of (label, attrs, count, end_pos) for one jar's diagnosis."""
    out = []
    U = t
    if NO_HIST.search(U) and not re.search(r"adenoma|serrad|hiperpl|carcinoma", U, re.I):
        return []
    for m in CANCER.finditer(U):
        pre = U[max(0, m.start() - 40):m.start()]
        if re.search(r"(?i)sin|negativ|no se observa|libre", pre):
            continue
        frag = m.group(0)
        depth = ("intramucosal" if re.search(r"(?i)intramucos|in situ", frag) else
                 "invasive" if re.search(r"(?i)infiltra|invasi|submucos|pt1", frag) else "unspecified")
        out.append(("HISTOLOGY_CANCER", {"depth": depth}, None, m.end()))
    for m in ADENOMA.finditer(U):
        pre = U[max(0, m.start() - 45):m.start()]
        if re.search(r"(?i)sin evidencia de (?:lesi[oó]n )?$|sin\s+$|negativ[oa] para\s+$", pre):
            out.append(("HISTOLOGY_NON_NEOPLASTIC", {}, None, m.end()))
            continue
        if re.search(r"(?i)carcinoma[^.]{0,30}$", pre):
            continue
        villous = "yes" if re.search(r"(?i)vellos", m.group(0)) else "no"
        n = m.group("n")
        cnt = (int(n) if n and n.isdigit() else NUM.get(fold(n), None)) if n else None
        out.append(("HISTOLOGY_ADENOMATOUS", {"villous": villous}, cnt, m.end()))
    for m in SERRATED.finditer(U):
        pre = U[max(0, m.start() - 25):m.start()]
        if re.search(r"(?i)sin|negativ", pre):
            continue
        n = m.group("n")
        cnt = (int(n) if n and n.isdigit() else NUM.get(fold(n), None)) if n else None
        out.append(("HISTOLOGY_SERRATED", {}, cnt, m.end()))
    if not out and NON_NEO.search(U):
        out.append(("HISTOLOGY_NON_NEOPLASTIC", {}, None, NON_NEO.search(U).end()))
    # de-duplicate overlapping serrated/adenoma hits ("ADENOMA SERRADO" matched by both)
    out.sort(key=lambda x: x[3])
    ded = []
    for h in out:
        if ded and h[3] - ded[-1][3] < 12 and {h[0], ded[-1][0]} == {"HISTOLOGY_ADENOMATOUS", "HISTOLOGY_SERRATED"}:
            ded[-1] = ("HISTOLOGY_SERRATED", {}, ded[-1][2] or h[2], max(h[3], ded[-1][3]))
            continue
        ded.append(h)
    if not any(c for _, _, c, _ in ded):
        m = AP_COUNT.search(U)
        if m and len([h for h in ded if h[0] != "HISTOLOGY_NON_NEOPLASTIC"]) == 1:
            w = m.group(1) or m.group(2)
            c = int(w) if w.isdigit() else NUM.get(fold(w))
            ded = [(a, b, c if a != "HISTOLOGY_NON_NEOPLASTIC" else None, d) for a, b, c_, d in ded]
    return ded


def dysplasias(t: str) -> list:
    out = []
    for m in DYSPLASIA.finditer(t):
        g = (m.group("g") or m.group("g2") or "").lower()
        if not g and not re.search(r"(?i)displasia", m.group(0)):
            continue
        neg = bool(m.group("neg"))
        out.append(({"grade": {"alto": "high", "bajo": "low"}.get(g, "")} | ({"polarity": "negated"} if neg else {}),
                    m.start()))
    return out


# ----------------------------------------------------------------------------- 5. build + link
def build(rid: str) -> tuple[Annotation, dict]:
    end, ap = read(rid, "END"), read(rid, "AP")
    spans, rels = {}, []

    def add(label, text, attrs=None, doc=""):
        sid = f"s{len(spans)}"
        spans[sid] = Span(sid, label, text, doc, attrs or {})
        return sid

    lesions = end_lesions(end, bool(ap.strip()))
    jars = ap_jars(ap) if ap.strip() else []
    multi = len(jars) >= 2
    jar_ids, neo = {}, {}
    for k, j in enumerate(jars):
        jid = add("AP_SAMPLE_LABEL", str(j["idx"] or k + 1), doc="AP") if multi else None
        j["sid"] = jid
        hist = ap_histology(j["text"])
        dys = dysplasias(j["text"])
        hsids = []
        for label, attrs, cnt, pos in hist:
            hs = add(label, label, attrs, "AP")
            hsids.append((hs, pos, label))
            if jid:
                rels.append((jid, "SAMPLE_HAS_HISTOLOGY", hs))
            if cnt:
                rels.append((hs, "HAS_COUNT", add("COUNT", str(cnt), doc="AP")))
        for attrs, pos in dys:
            # attach to the nearest preceding histology, else to every neoplastic histology in the jar
            prev = [h for h in hsids if h[1] <= pos + 5 and h[2] != "HISTOLOGY_NON_NEOPLASTIC"]
            targets = [prev[-1]] if prev else [h for h in hsids if h[2] != "HISTOLOGY_NON_NEOPLASTIC"]
            for hs, _, _ in targets:
                rels.append((hs, "HISTOLOGY_HAS_DYSPLASIA", add("DYSPLASIA", "DISPLASIA", dict(attrs), "AP")))
        neo[j["idx"] or k + 1] = any(h[0] != "HISTOLOGY_NON_NEOPLASTIC" for h in hist)
        if jid:
            jar_ids[j["idx"] or k + 1] = jid

    les_ids = []
    for le in lesions:
        ls = add("LESION", "lesion", doc="END")
        les_ids.append(ls)
        if le["count"] > 1:
            rels.append((ls, "HAS_COUNT", add("COUNT", str(le["count"]), doc="END")))
        for z in le["sizes"]:
            rels.append((ls, "HAS_SIZE", add("SIZE", z, doc="END")))
        loc_txt = " ".join(sorted(le["loc"])) or ""
        if loc_txt:
            rels.append((ls, "HAS_LOCATION", add("LOCATION", loc_txt.replace("recto", "recto").replace("sigma", "sigma"), doc="END")))
        if le["status"] != "recovered":
            rels.append((ls, "HAS_RETRIEVAL", add("RETRIEVAL_STATUS", le["status"], {"value": le["status"]}, "END")))

    info = {"lesions": len(lesions), "jars": len(jars), "linked_by": {}}
    if multi:
        claimed, links = set(), {}
        recovered = [k for k, le in enumerate(lesions) if le["status"] == "recovered"]
        for k in recovered:  # explicit jar references
            ref = [r for r in lesions[k]["jars"] if r in jar_ids]
            if ref:
                links[k] = ref; claimed |= set(ref); info["linked_by"][k] = "jar_ref"
        free = [k for k in recovered if k not in links]
        for k in list(free):  # location
            cand = [j["idx"] or n + 1 for n, j in enumerate(jars)
                    if (j["idx"] or n + 1) not in claimed and loc_compatible(lesions[k]["loc"], j["loc"])]
            if len(cand) == 1:
                links[k] = cand; claimed |= set(cand); free.remove(k); info["linked_by"][k] = "location"
        unclaimed = [j["idx"] or n + 1 for n, j in enumerate(jars) if (j["idx"] or n + 1) not in claimed]
        if free and len(free) == len(unclaimed):  # order
            for k, ji in zip(free, unclaimed):
                links[k] = [ji]; info["linked_by"][k] = "order"
            claimed |= set(unclaimed); free = []
        elif free and unclaimed:  # unlinkable: all unclaimed jars (errs towards surveillance)
            for k in free:
                links[k] = list(unclaimed); info["linked_by"][k] = "all_unclaimed"
            claimed |= set(unclaimed); free = []
        for k, js in links.items():
            for ji in js:
                rels.append((les_ids[k], "LIKELY_SAME_LESION", jar_ids[ji]))
        for ji, jid in jar_ids.items():  # jar with neoplastic histology but no END lesion -> placeholder
            if ji not in claimed and neo.get(ji):
                ls = add("LESION", "placeholder", doc="END")
                rels.append((ls, "LIKELY_SAME_LESION", jid))
                info["linked_by"][f"jar{ji}"] = "placeholder"
    elif jars and not lesions and any(neo.values()):
        add("LESION", "placeholder", doc="END")  # AP with one jar but no lesion found in the END
        info["linked_by"]["jar"] = "placeholder"
    return Annotation(spans, rels), info


def predict(rid: str):
    ann, info = build(rid)
    return derive(ann), ann, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, help="predictions CSV (refuses to overwrite)")
    ap.add_argument("--show", help="print the extracted schema of one case (train cases only)")
    ap.add_argument("--final", action="store_true", help="also predict the test split (only once B0 is frozen)")
    a = ap.parse_args()
    if a.show:
        sp = {r["record_id"]: r for r in csv.DictReader(open(ROOT / "systems/splits/splits_v1.csv", encoding="utf-8"))}
        if sp[a.show]["split"] != "train" or sp[a.show]["cv_fold"] == "4":
            sys.exit("--show is limited to the development folds 0-3")
        r, ann, info = predict(a.show)
        print(a.show, r.interval_label, r.triggers, r.flags, info)
        for s in ann.spans.values():
            print("  ", s.id, s.label, s.text, s.attrs)
        for x in ann.relations:
            print("  ", x)
        return
    out = a.out or HERE / "predictions/rules_dev.csv"
    if a.out and out.exists():
        sys.exit(f"{out} exists; choose a new name")
    split = {r["record_id"]: r["split"] for r in csv.DictReader(open(ROOT / "systems/splits/splits_v1.csv", encoding="utf-8"))}
    ids = [i for i in sorted(split) if a.final or split[i] == "train"]
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record_id", "prediction", "triggers", "flags"])
        for i in ids:
            r, _, _ = predict(i)
            w.writerow([i, r.interval_label, "|".join(r.triggers), "|".join(r.flags)])
    print(f"wrote {len(ids)} predictions to {out}")


if __name__ == "__main__":
    main()
