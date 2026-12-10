# POLIPO-ES systems

Prediction systems for the surveillance decision (`3y` vs `10y_or_screening`; hospital labels
`3 AÑOS` / `NINGUNO`). Design in `docs/annotation_procedure.md`, phase G and D22; data split in
D24. This folder is separate from `preannotation/`, which builds the annotated corpus.

All systems run locally. Model training and inference go through Slurm (`sbatch`), never on the
login node, and no clinical text is sent to external services. Outputs store record IDs,
predictions and metrics only, never report text.

## Shared parts

| Folder | Content | Status |
|---|---|---|
| `splits/` | locked train/test split, 5 CV folds, 25 development cases | done (v1, 2026-12-02) |
| `eval/` | `evaluate.py`: confusion matrix; sensitivity, specificity, PPV, NPV, accuracy with Wilson 95 % CIs; F1 per class and macro-F1; Cohen's kappa; exact McNemar; per stratum; per case and per duplicate group; with and without the authors' relabels. Refuses the test split without `--final` | done |

## Systems

| Folder | System | Needs annotated gold? | Status |
|---|---|---|---|
| `B0_rules/` | B0-crude (frozen copy of the D21 check) and B0-rules (rule-based schema extraction + guideline decision engine) | no | frozen v1; fold 4: sens. 0.976, spec. 0.971 |
| `B1_encoder_cls/` | 6 fine-tuned encoders and TF-IDF + LR, case text → label; pre-registered | no | done; selected TF-IDF + LR; fold 4: sens. 0.976, spec. 0.829 (B0 better, p = 0.006) |
| `B2_llm_direct/` | 6 local LLMs deciding from the consensus rules in the prompt; pre-registered, frozen | no | done; selected Gemma-4-31B; fold 4 and test without errors |
| `M1_encoder_ie/` | encoder pipeline extracting entities and relations, decision by §9 rules (main system) | yes | after phase F |
| `M2_llm_lora/` | local LLM fine-tuned with LoRA to emit the extraction JSON | yes | after phase F |

Each system folder has its own README: what the system is, its input, how to run it, where
predictions are written, and its results.

## Rules for every system

- **Hand-built systems** (rules, prompts: the developer is the learner): develop on CV folds 0–3 only, score fold 4 once when frozen (honest pre-test estimate), report both (D25).
- **Baselines B1, B2**: select inside folds 0–3 (B1: 4-fold CV), score fold 4 once, like B0 (D25).
- **Extraction models** (M1, M2): 5-fold out-of-fold cross-validation over the gold corpus (G.2).
- Use only `split == train` for development; compare by `cv_fold`; one final run on test.
- Never feed system predictions to the annotation tasks: annotation is blind to any decision (D20).
- B1 learns the hospital labels, including the known sheet errors; report this as a limitation.
