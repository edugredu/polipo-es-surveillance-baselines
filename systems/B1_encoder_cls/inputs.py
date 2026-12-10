#!/usr/bin/env python3
"""Case inputs for B1 (and later B2): the END and AP text a model is allowed to read.

Pre-registered (README.md):
- END: from `Informe` up to `Complicaciones` (Informe, Procedimientos, Conclusiones).
  `Complicaciones` and `Recomendaciones` are left out: the guideline (§7.4) excludes the
  recommendation from the evidence, so the model cannot read a decision written by the endoscopist.
- AP: the `Diagnóstico` section if present, otherwise the whole AP; empty when there is no AP.
  The gross description (`Descripción Macroscópica`) is left out: its sizes are specimen sizes
  that the guideline says never to use (§8.2).
- Whitespace is normalised; nothing else is changed.

Standard library only.
"""
import pathlib, re, unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS = ROOT / "Datos/corpus"


def _read(rid, kind, corpus=CORPUS):
    p = corpus / kind / f"{rid}-{kind}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _fold(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def _between(text, start, ends):
    f = _fold(text)
    i = f.find(start)
    if i < 0:
        return None
    j = min([k for k in (f.find(e, i + len(start)) for e in ends) if k > 0], default=len(text))
    return text[i:j]


def end_text(raw):
    t = _between(raw, "informe", ("complicaciones", "recomendaciones"))
    return re.sub(r"\s+", " ", t if t is not None else raw).strip()


def ap_text(raw):
    if not raw.strip():
        return ""
    t = _between(raw, "diagn", ("comentario", "nota:"))
    return re.sub(r"\s+", " ", t if t is not None else raw).strip()


def case_input(rid, read=_read):
    """(END text, AP text) of a case; `read(rid, kind)` can be replaced (e.g. by a perturbed reader)."""
    return end_text(read(rid, "END")), ap_text(read(rid, "AP"))
