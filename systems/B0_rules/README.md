# B0 — rule-based systems

Two rule-based systems for the surveillance decision. Neither needs annotated data: rules read
the report text and the guideline decides.

| System | File | What it is | Status |
|---|---|---|---|
| **B0-crude** | `crude_v1_6.py` (run with `run_crude.py`) | Case-level patterns + §9 rules, no lesion–jar linking. Verbatim copy of `preannotation/schema_sufficiency_check_v1_6.py` (D21). | frozen |
| **B0-rules** | `rules.py` | Rule-based extraction of the v1.6 schema (lesions, sizes, counts, locations, retrieval, jars, histology, dysplasia, links) passed to the unmodified guideline decision engine. | **frozen v1, 2026-12-02** |

## Clinical basis: the decision rules come from the Spanish consensus

B0-rules does not learn the decision; it applies the rules of the Spanish consensus on
post-polypectomy surveillance (`paper.pdf`), as written in the annotation guideline v1.6
(§3, §9), which the clinicians approved. The decision engine is the guideline's own script.

| Finding (after polypectomy) | Decision | Source |
|---|---|---|
| Any advanced lesion: adenoma ≥10 mm, villous component, high-grade dysplasia, intramucosal carcinoma, serrated lesion ≥10 mm (hyperplastic included) or with dysplasia, lesion ≥10 mm resected and not recovered | `3y` | consensus Table 2, p. 8; guideline §3 |
| Three or more adenomas (non-recovered lesions <10 mm outside the rectosigma count as adenomas) | `3y` | consensus Figure 1, p. 8; guideline §9 |
| One or two non-advanced adenomas, or non-advanced serrated lesions | `10y_or_screening` | consensus Figure 1 |
| No lesion, or only non-neoplastic lesions | `10y_or_screening` | guideline §3, §9 |
| Carcinoma that is not intramucosal; situations outside the flowchart | `special_review_required` (scored as `3y`) | guideline §2.4, §9.3 |

What the rules add is the **extraction**: finding in free text the lesions, sizes, jars and
histology that these rules need. That part is built from the literature (next section), not
from the consensus, and is where the errors come from.

## B0-rules: design and sources

The design follows the published rule/NLP surveillance systems: extract lesion- and
specimen-level variables, link them, then apply the guideline deterministically.

| Module | What it does | Follows |
|---|---|---|
| 1. Sectioning | END `Informe`; AP `Diagnóstico` | Harkema 2011 |
| 2. Lesion segments | Groups each lesion mention with the sentences that follow it (resection, retrieval, jar), because loss is often reported later (guideline §9.2). Items of a list inherit the header's context; the header itself is not counted. Statements like "[report excerpt omitted]" become one lesion per location. | Harkema 2011; guideline §8–§9 |
| 3. Negation and scope | ConText-style triggers ("no se observan", "sin", "descartar", …) with terminators ("salvo", "excepto", "pero"). "SIN DISPLASIA" is a negated dysplasia; "SIN EVIDENCIA DE LESIÓN ADENOMATOSA" is non-neoplastic (guideline §5.1). | Harkema 2011 (ConText) |
| 4. Attributes | Regular expressions: sizes with typos (`mms`, `mmmm`), ranges, lists, comparators ("menor de 1 cm"); distances ("a 25 cm del margen"[report excerpt omitted]"lesión"[report excerpt omitted]"dos pólipos sésiles de 5mm ... (Bote 1). ... un pólipo sésil de 7mm ... (Bote 2)"
AP   "[report excerpt omitted]"
lesion 1: count 2, 5 mm, ciego      --jar reference "Bote 1"[report excerpt omitted]"Bote 2"[report excerpt omitted]"dos ... en transverso y otro ... en descendente"[report excerpt omitted]"de entre 5 y 7 mm"[report excerpt omitted]"MUCOSA COLÓNICA CON NEOVASCULARIZACIÓN …"[report excerpt omitted]"DISPLASIA DE GRADO BAJO" (inverted order) has no grade | §11.11 | grade missing (treated as low, no decision change) |
| Two jars from the same segment cannot be told apart by location or distance | `[case]` | false 3y |

### Limitations to state in the paper

- Single centre; rules written by one developer.
- No honest temporal validation: the rules saw 2022–2025 cases in folds 0–3. Per-year counts are descriptive only. B1 can be validated temporally.
- The reference is the corpus label (hospital label plus the 8 recorded corrections), taken as correct (D26); results are also given with the hospital's original label for the 4 author corrections.
- Brittle to typos (above).

## Files

| File | Content |
|---|---|
| `crude_v1_6.py`, `run_crude.py` | B0-crude and its runner |
| `rules.py` | B0-rules |
| `predictions/crude_v1_6.csv` | B0-crude, all 741 cases (`record_id`, `prediction`) |
| `predictions/rules_v1.csv` | B0-rules v1, the 594 train cases (`record_id`, `prediction`, `triggers`, `flags`) |
| `predictions/rules_v1_errors_f4.csv` | fold-4 errors (IDs, labels, triggers; no text) |
| `predictions/rules_dev*.csv` | working files of the development loop |
| `extraction_check.py`, `ablation.py`, `robustness.py` | further evaluation (import `rules.py`, never modify it) |

Frozen hashes (sha256):

| File | sha256 |
|---|---|
| `rules.py` (v1) | `bc3be7792374011c29127a0e92404609635b1dbb96acbfbfbb2a69041a2d7027` |
| `crude_v1_6.py` | `ed72aaf9c1cdd9c6f7a04976b9b2bd648d436b02faeb6daeb210be146ed9361f` |
| `../../preannotation/derive_surveillance_decision_v1_6.py` | `ea3d479677c155fc01550447c1a25b539b096cc6bfd10abe6e4d62777028f6d2` |
| `../eval/evaluate.py` (kappa interval clipped; sensitivity with abstentions as errors) | `0f73c0e5da17185aad68ac3601ef401b65d43e4473fbadb380946167bac8f3e9` |
| `../eval/extraction.py` | `3442b649ce293c4487df6eed9ca624898d6a503b9f37b66b3a13839103459199` |

## Pending

- Run `extraction.py` on the adjudicated phase C and D gold when the INCEpTION exports arrive (needs a reader for the UIMA CAS JSON export).
- Test run with the other systems, once all are frozen.
- Test run (`rules.py --out … --final`, then `evaluate.py --split test --final`) only when every system is frozen.
