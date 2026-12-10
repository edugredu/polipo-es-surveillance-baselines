# Splits v1 — train/test, cross-validation folds, development cases

Decision D24 in `docs/annotation_procedure.md`. Generated on 2026-12-02 by
`make_splits.py --write` (seed `20261202`, Python 3.13.5; the draw uses `random.Random.sample`). **The test split is locked**: do not regenerate,
edit or replace `splits_v1.csv`. If a new split is ever needed, write `splits_v2.csv` and
record why in the procedure.

| File | sha256 |
|---|---|
| `splits_v1.csv` | `8a1aee132b839d6a75caf2587d5675bbd1f78981af2a64f8734e7bf3aa98a55d` |
| `make_splits.py` | `1e6404e00330757a4047ea4e2dbfba61ebe9a3ae6b31792b62910f4b52c5da19` |
| `../../preannotation/schema_sufficiency_check_v1_6.py` (AP proxy) | `ed72aaf9c1cdd9c6f7a04976b9b2bd648d436b02faeb6daeb210be146ed9361f` |

## Columns of `splits_v1.csv`

| Column | Meaning |
|---|---|
| `record_id` | corpus case |
| `split` | `train` (594) or `test` (147) |
| `cv_fold` | 0–4 for train cases; empty for test |
| `dev25` | `yes` for the 25 phase D development cases (all in train) |
| `stratum` | clinical situation used for stratification (below) |
| `label`, `has_ap`, `year`, `label_source`, `flags` | copied from `Datos/corpus/corpus.csv` |
| `relabelled` | `yes` for the 8 cases whose label was corrected (`docs/corpus_adjudication.csv`) |
| `fixed_train` | why a case could not go to test: `phase_C_example` or `guideline_example` |
| `group`, `group_size` | near-duplicate group; a group never straddles train/test or two folds |

No report text is stored here.

## How the split was made

1. **Strata.** Corrected label × END-only/END+AP × clinical situation:

   | Stratum | Source of the situation | Total | Test |
   |---|---|---:|---:|
   | `3y_ge10mm` | hospital reason: adenoma or serrated ≥10 mm | 116 | 23 |
   | `3y_multiple_and_large` | reason: ≥3 adenomas and a large or advanced one | 57 | 11 |
   | `3y_ge3_adenomas` | reason: ≥3 adenomas only | 48 | 10 |
   | `3y_histology` | reason: villous, high-grade dysplasia or serrated | 41 | 8 |
   | `N_AP_adenoma` | AP diagnosis mentions a tubular/villous adenoma (crude proxy) | 120 | 24 |
   | `N_AP_no_adenoma` | AP serrated/hyperplastic or non-neoplastic | 31 | 6 |
   | `N_END_poor_prep` | END-only, reason mentions poor preparation | 22 | 4 |
   | `N_END_other` | END-only, the rest | 306 | 61 |

   The 8 relabelled cases keep the hospital's original reason in `corpus.csv`, so their stratum
   comes from the adjudication register instead. The AP proxy only balances the split; a proxy
   error makes the split slightly less balanced, never invalid.

2. **Groups.** Cases with identical normalised END+AP text, or with END and AP both ≥0.98
   similar, form one group (D11). All 19 multi-case groups are END-only normal exams written from
   the same template; no case with AP is duplicated. The two groups larger than 10 cases
   (72 and 16) are kept in train, so the test does not weigh one template text dozens of times.
   The test therefore holds fewer templated normal exams than the corpus, which makes it slightly
   harder, not easier.

3. **Fixed train.** The 15 phase C examples and the 20 corpus cases behind the guideline's
   worked examples (35 cases; `docs/annotationGuidelines/v1_6_pending_changes.md` §H) are never
   in test: the pre-annotation prompt and the guideline are built on them.

4. **Test.** 20 % of each stratum, drawn at random from the eligible groups.

5. **Cross-validation.** The 594 train cases are dealt into 5 folds, stratified by stratum and
   grouped. Each fold has 42 `3y` cases; sizes 112–141 (the 72-case template group sits in fold 1).

6. **Development set (phase D).** 25 train cases outside the fixed-train set, one per group:
   `3y` 10, `NINGUNO` with AP 9, `NINGUNO` END-only 6 (`annotation_procedure.md` §3b).

## Checks after the draw

| | Train | Test | Corpus |
|---|---:|---:|---:|
| `3 AÑOS` | 210 (35.4 %) | 52 (35.4 %) | 35.4 % |
| END+AP | 330 | 82 | |
| 2022 / 2023 / 2024 / 2025 | 82 / 119 / 123 / 270 | 24 / 35 / 29 / 59 | |
| Relabelled by the clinician | 4 | 0 | |
| Relabelled by the authors | 1 (`[case]`) | 3 (`[case]`, `[case]`, `[case]`) | |
| Flagged (`other_pathology`, `retrieval_not_recovered`, `ap_from_supplement`) | 16 | 2 | |

Labels are taken as correct (D26). Results are reported with the corpus labels and with the
hospital's original label for the 4 author corrections (F.4); 3 of those 4 are in test.

## How systems use it

- Develop, tune and select **only on train**, comparing systems by 5-fold cross-validation
  (`cv_fold`). Then retrain on all train cases and evaluate **once** on test.
- **Duplicates count once.** 146 cases sit in multi-case template groups: 129 in train (the 72-case group fills most of CV fold 1) and 17 in test (5 groups of 2–7; 135 distinct texts). The evaluator reports metrics per case and per group (each group weighted 1/`group_size`), and trainable systems keep one case per group in each training fold, so one template text cannot dominate training or model selection.
- Do not read test reports or inspect test errors before every choice is frozen.
- Phase G.8a also reports cross-validation over the whole gold corpus; that uses its own folds
  built later, not these.
