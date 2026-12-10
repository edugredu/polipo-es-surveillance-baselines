#!/usr/bin/env python3
"""Robustness of B0-rules v1 to typos in the reports (after Zecevic 2026).

At level k (1-5), k perturbations are applied to each report (END and AP), each on a randomly
chosen occurrence of a domain term (polyp terminology, histology, units, retrieval verbs). The
perturbation types were fixed in advance from guideline §7.5 and typos seen in the corpus:

| Type | Example |
|---|---|
| accent dropped | `pólipo` -> `polipo` |
| adjacent letters swapped | `pediculado` -> `pediculaod` |
| letter deleted | `pólipo` -> `póipo` |
| letter doubled | `adenoma` -> `adennoma` |
| unit variant | `mm` -> `mms`, `mmmm`, ` mm`, `mm.` |

Scored on fold 4 (held out) with 5 seeds per level; the rules are not changed afterwards.
B0-rules is imported, not modified. Prints metrics only, never text.
Usage: python3 systems/B0_rules/robustness.py
"""
import csv, pathlib, random, re, statistics, sys, unicodedata

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "systems/eval"))
import rules  # noqa: E402
from evaluate import NORMALISE, metrics  # noqa: E402

TERMS = re.compile(r"(?i)\b(p[oó]lipos?|lesi[oó]n(?:es)?|adenomas?|tubular(?:es)?|tubulovellos[oa]s?|vellos[oa]s?|"
                   r"displasia|grado|alto|bajo|s[eé]sil(?:es)?|pediculad[oa]s?|serrad[oa]s?|hiperpl[aá]sic[oa]s?|"
                   r"recupera\w*|rese\w+|extirp\w+|bote|sigma|recto|ciego|transverso|colon|carcinoma|intramucos[oa])\b|"
                   r"(?<=\d)\s?mm\b")
SEEDS, LEVELS = range(5), range(1, 6)


def strip_accents(w):
    return "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")


def perturb_word(w, rng):
    if w.strip().lower() == "mm":
        return rng.choice(["mms", "mmmm", " mm", "mm."])
    kinds = ["swap", "delete", "double"] + (["accent"] if strip_accents(w) != w else [])
    k = rng.choice(kinds)
    if k == "accent":
        return strip_accents(w)
    i = rng.randrange(1, len(w) - 1) if len(w) > 2 else 0
    if k == "swap" and len(w) > 3:
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if k == "delete" and len(w) > 3:
        return w[:i] + w[i + 1:]
    return w[:i] + w[i] + w[i:]


def perturb(text, level, rng):
    for _ in range(level):
        ms = list(TERMS.finditer(text))
        if not ms:
            break
        m = rng.choice(ms)
        text = text[:m.start()] + perturb_word(m.group(0), rng) + text[m.end():]
    return text


def main():
    sp = {r["record_id"]: r for r in csv.DictReader(open(ROOT / "systems/splits/splits_v1.csv", encoding="utf-8"))}
    ids = sorted(i for i, r in sp.items() if r["split"] == "train" and r["cv_fold"] == "4")
    gold = {i: NORMALISE[sp[i]["label"]] for i in ids}
    orig_read = rules.read
    clean = {i: rules.predict(i)[0].interval_label for i in ids}
    m0 = metrics([(gold[i], NORMALISE[clean[i]], 1.0) for i in ids])
    print(f"fold 4 (held out), n={len(ids)}; clean: accuracy {m0['accuracy'][0]:.3f}  sensitivity {m0['sensitivity'][0]:.3f}"
          f"  specificity {m0['specificity'][0]:.3f}  macro-F1 {m0['macro_f1']:.3f}\n")
    print(f"{'typos per report':<18}{'accuracy':>18}{'sensitivity':>18}{'specificity':>18}{'macro-F1':>18}{'changed decisions':>20}")
    for level in LEVELS:
        acc, sen, spe, f1, chg = [], [], [], [], []
        for seed in SEEDS:
            cache = {}

            def read(rid, kind, seed=seed, level=level):
                key = (rid, kind)
                if key not in cache:
                    rng = random.Random(f"{seed}-{level}-{rid}-{kind}")
                    cache[key] = perturb(orig_read(rid, kind), level, rng)
                return cache[key]
            rules.read = read
            pred = {i: rules.predict(i)[0].interval_label for i in ids}
            rules.read = orig_read
            m = metrics([(gold[i], NORMALISE[pred[i]], 1.0) for i in ids])
            acc.append(m["accuracy"][0]); sen.append(m["sensitivity"][0]); spe.append(m["specificity"][0])
            f1.append(m["macro_f1"]); chg.append(sum(NORMALISE[pred[i]] != NORMALISE[clean[i]] for i in ids))
        fmt = lambda v: f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}"
        print(f"{level:<18}{fmt(acc):>18}{fmt(sen):>18}{fmt(spe):>18}{fmt(f1):>18}{statistics.mean(chg):>16.1f} / {len(ids)}")


if __name__ == "__main__":
    main()
