# Final evaluation on the locked test split (run once)

The 147 test cases are scored **once**, after B0, B1 and B2 are all frozen (D24, D25). This folder
fixes the procedure in advance so that no choice is made after seeing test results.

## Preconditions (check before running)

- B0-rules v1 frozen: `systems/B0_rules/rules.py` sha256 `bc3be779…` (B0 README).
- B1 frozen: selected TF-IDF + logistic regression; code hashes in `systems/B1_encoder_cls/prereg_hashes_2026-12-02.txt`.
- B2 frozen: selected configuration recorded in `systems/B2_llm_direct/` after stage 3; code hashes in `prereg_hashes_2026-12-04.txt`.
- Hashes re-checked by `check_frozen.sh`; any mismatch stops the run.

## Status (2026-12-07): scored once

`check_frozen.sh` passed ("all frozen") and `score.sh` was run once on 2026-12-07; outputs in `results/` (IDs and numbers only). B2 is the stage-1 selection (Gemma-4-31B, `steps`, thinking off) at k = 5, format A; `pred_B2_test.csv` is a copy of `systems/B2_llm_direct/predictions/test/gemma-4-31B-it__steps__fmtA__think-off__k5.csv` (735 generations, 0 parse failures).

Test split, corpus labels (n = 147, 52 three-year):

| System | TP | FN | FP | TN | Sensitivity [95 % CI] | Specificity [95 % CI] | Accuracy | κ | Macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| B0-rules v1 | 51 | 1 | 5 | 90 | 0.981 [0.899–0.997] | 0.947 [0.883–0.977] | 0.959 | 0.912 | 0.956 |
| B1 TF-IDF + LR | 48 | 4 | 6 | 89 | 0.923 [0.818–0.970] | 0.937 [0.869–0.971] | 0.932 | 0.852 | 0.926 |
| B2 Gemma-4-31B | 52 | 0 | 0 | 95 | 1.000 [0.931–1.000] | 1.000 [0.961–1.000] | 1.000 | 1.000 | 1.000 |

Exact McNemar (discordant pairs, corpus labels): B0 vs B1 9/5, p = 0.424; B0 vs B2 0/6, p = 0.031; B1 vs B2 0/10, p = 0.002. With the authors' relabels reverted: B2 FN 2, FP 1 (the three relabelled test cases); B0 vs B2 p = 0.219, B1 vs B2 p = 0.021. B0's five over-surveillance errors include three `cannot_determine` outputs (scored as three-year). B1 AUROC 0.988; B2 AUROC 1.000 (Brier 0.0003).

No system is changed after this run.

## Steps

1. `bash systems/final_eval/check_frozen.sh`
2. B0: `python3 systems/B0_rules/rules.py --out systems/final_eval/pred_B0_test.csv --final` (login node, stdlib).
3. B1: `MODE=final EXTRA=--final` job for TF-IDF + LR on all 594 development cases, three seeds (`slurm/one.sbatch`), then seed averaging.
4. B2: the selected configuration with `--cases test --final` (k = 5, format A), on the DGX.
5. `bash systems/final_eval/score.sh`: `evaluate.py --split test --final` for each system, exact McNemar for each pair, outputs written to `systems/final_eval/results/` (numbers and IDs only).
6. Record the results as a decision in `docs/annotation_procedure.md` and fill the manuscript's test-set section. No system is changed afterwards.
