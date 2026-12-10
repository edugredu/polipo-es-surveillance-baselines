# B1 — fine-tuned encoder: case text → surveillance label

B1 learns the decision directly from the text of the case (END + AP), with the corpus label as
the target (D26). It needs no annotated spans. It is the supervised counterpart of B0: no rules,
no explanation by construction, but expected to be robust to wording and typos. Literature:
`docs/related_work/case_classification/README.md`.

## Pre-registration (fixed on 2026-12-02, before any B1 result was seen)

Everything below was decided before the first training run; the hash of this section's source
files is recorded at the end. Any later change is listed under *Deviations*.

### Input

`inputs.py`: END from `Informe` to `Complicaciones` (Informe, Procedimientos, Conclusiones) and
AP `Diagnóstico` (whole AP if no such header), whitespace normalised, encoded as a text pair
(END, AP) with truncation of the END only, so the AP is never cut. Left out:

- END `Recomendaciones` and `Complicaciones`: the guideline excludes the recommendation from
  the evidence (§7.4). Leakage check on the 594 train cases: `Recomendaciones` is non-empty in 7
  and never mentions an interval; no END section mentions one.
- AP gross description: specimen sizes, which the guideline never uses (§8.2).

The word `CRIBADO` (screening programme) appears in the AP header of 46 `3y` and 6 `NINGUNO`
train cases. It does not state the decision but is a possible shortcut; the attribution analysis
checks whether B1 relies on it.

### Candidates

| Candidate | Size | Type | Why (source) |
|---|---|---|---|
| `PlanTL-GOB-ES/roberta-base-biomedical-clinical-es` | base | Spanish biomedical-clinical | Carrino 2022 |
| `PlanTL-GOB-ES/bsc-bio-ehr-es` | base | Spanish biomedical + EHR | Carrino 2022 |
| `IIC/RigoBERTa-Clinical` | large | Spanish clinical (from RigoBERTa 2) | successor of the best model in García Subies 2024; non-commercial licence |
| `llange/xlm-roberta-large-spanish-clinical` (CLIN-X ES) | large | clinical XLM-R | Lange 2022 |
| `IIC/RigoBERTa-2.0` | large | general Spanish | best model in García Subies 2024 (JAMIA) |
| `FacebookAI/xlm-roberta-large` | large | general multilingual | base of CLIN-X and RigoBERTa; reference |
| `tfidf_lr` | — | TF-IDF word 1–2-grams + L2 logistic regression (C = 1) | non-neural baseline required with ~600 documents (Gao 2021) |

The general Spanish `roberta-base/large-bne` models were intended but their PlanTL repositories
no longer hold weights (checked 2026-12-02).

### Training

| Setting | Value | Source |
|---|---|---|
| Optimiser | AdamW (bias-corrected), weight decay 0.01 (not on bias/LayerNorm) | Mosbach 2021; Zhang 2021 |
| Learning rate | 2e-5 (base), 1e-5 (large); linear warm-up 10 %, linear decay | Mosbach 2021 |
| Epochs, batch | 10 epochs, batch 16, no early stopping | Mosbach 2021; Zhang 2021 (longer training with few samples) |
| Length | 512 tokens, END truncated first | reports are short (END median 48 words, AP 11) |
| Precision, clipping | bf16 autocast, gradient norm 1.0 | |
| Loss | cross-entropy, no class weights (35 % `3y`) | |
| Seeds | 13, 42, 2026; report mean ± SD; the system's prediction averages the seeds' probabilities, threshold 0.5 | Dodge 2020 |
| Duplicates | one case per near-duplicate group in every training set | splits README |
| Saved models | `holdout`, `temporal`, `final` only, in `models/` (not `/scratch`) | reproducibility; data governance |

No hyperparameter search: the values above are fixed for every candidate.

### Selection and estimation (consistent with B0, D25)

1. **Selection (`--mode cv4`)**: 4-fold CV inside train folds 0–3 (482 cases). Criterion,
   fixed now: **macro-F1 of the seed-averaged probabilities at 0.5**; ties within 0.005 broken by
   AUROC, then by the smaller model (`aggregate.py`). Fold 4 is not touched at this stage.
2. **Estimation (`--mode holdout`)**: the selected candidate is trained on folds 0–3 and scored
   **once** on fold 4, the same 112 cases as B0 (`evaluate.py --compare` gives McNemar against
   B0-rules). The other candidates' fold-4 scores are reported as descriptive.
3. **Test (`--mode final --final`)**: once B0, B1 and B2 are all frozen.

### Pre-registered analyses

| Analysis | Mode | Question | Source |
|---|---|---|---|
| Errors per stratum | cv4, holdout | Does B1 fail near the thresholds (≥10 mm, ≥3 adenomas) where numbers decide? | Wallace 2019; Thawani 2021 |
| Temporal validation | `temporal` | Train on 2022–24 train cases, score 2025 train cases: does it hold over time? (B0 cannot be validated this way.) | TRIPOD+AI |
| Robustness | `holdout --robustness` | Same typo perturbations and seeds as B0 (`B0_rules/robustness.py`) on fold 4 | Zecevic 2026 |
| Learning curve | `curve` (25, 50, 100 %) | How much labelled data does B1 need? | procedure G.7 |
| Calibration | all | AUROC and Brier score | Guo 2017 |
| Attribution (optional) | holdout | Which tokens drive decisions (sizes? `CRIBADO`?); Integrated Gradients, not attention; output kept local | Sundararajan 2017; Jain & Wallace 2019 |

## Results (2026-12-02/03; corpus labels, D26)

Code unchanged since the pre-registration: `train.py`, `inputs.py`, `aggregate.py` and
`../eval/evaluate.py` have the hashes in `prereg_hashes_2026-12-02.txt`; `analyze.py` was written
afterwards and only reads prediction files. 39 + 21 Slurm tasks, all completed on the DGX A100s.

### 1. Selection: 4-fold CV inside folds 0–3 (482 cases, seed-averaged probabilities)

| Candidate | Macro-F1 | AUROC | Brier | Sens. 3y | Spec. | Macro-F1 per seed (mean ± SD) |
|---|---|---|---|---|---|---|
| **TF-IDF + LR** | **0.881** | 0.953 | 0.104 | 0.881 | 0.895 | 0.881 ± 0.000 |
| RigoBERTa-Clinical | 0.856 | 0.950 | 0.094 | 0.786 | 0.917 | 0.851 ± 0.011 |
| roberta-base-biomedical-clinical-es | 0.855 | 0.940 | 0.104 | 0.804 | 0.904 | 0.848 ± 0.004 |
| bsc-bio-ehr-es | 0.850 | 0.940 | 0.106 | 0.780 | 0.911 | 0.842 ± 0.019 |
| RigoBERTa-2.0 | 0.842 | 0.937 | 0.108 | 0.792 | 0.892 | 0.839 ± 0.005 |
| xlm-roberta-large | 0.840 | 0.931 | 0.104 | 0.851 | 0.850 | 0.826 ± 0.003 |
| CLIN-X ES | 0.795 | 0.905 | 0.138 | 0.780 | 0.825 | 0.793 ± 0.008 |

**Selected by the pre-registered rule: TF-IDF + logistic regression** (no other candidate within
0.005). With ~270–300 deduplicated training cases per fold, no encoder beat the bag-of-words
baseline. This is consistent with Gao 2021, where BERT often did not beat simpler architectures
in clinical document classification when the label depends on a few key words or phrases. It
does **not** replicate García Subies 2024 (general models better than clinical ones): here the
clinical RigoBERTa-Clinical (0.856) was slightly ahead of the general RigoBERTa-2.0 (0.842) and
XLM-R (0.840), differences within seed noise at this data size. TF-IDF + LR is deterministic, so
its three seeds are identical (SD 0.000) and seed averaging does nothing for it. B1's system is
TF-IDF + LR (`predictions/cv4/SELECTION.txt`).

### 2. Held-out fold 4 (112 cases, scored once; same cases as B0)

| System | Sens. 3y | Spec. | PPV | Accuracy | κ | Macro-F1 | AUROC | Brier | FN / FP |
|---|---|---|---|---|---|---|---|---|---|
| **B1 = TF-IDF + LR (selected)** | 0.976 [0.877–0.996] | 0.829 [0.724–0.899] | 0.774 | 0.884 [0.811–0.931] | 0.765 | 0.881 | 0.953 | 0.107 | 1 / 12 |
| B0-rules v1 (for reference) | 0.976 | 0.971 | 0.953 | 0.973 | 0.943 | 0.972 | — | — | 1 / 2 |

- **B0-rules beats B1** on the same cases: right on 11 where B1 fails, wrong on 1 where B1 is
  right (exact McNemar p = 0.006). The difference is over-surveillance (12 FP vs 2).
- Other candidates on fold 4 (descriptive, not used for any choice): macro-F1 bsc-bio-ehr-es
  0.935, roberta-base-biomedical-clinical-es 0.908, RigoBERTa-Clinical 0.889, xlm-roberta-large
  0.872, CLIN-X ES 0.871, RigoBERTa-2.0 0.852. The ranking differs from the CV ranking: with 112
  cases the candidates cannot be separated, and choosing the fold-4 best would be selection on
  the held-out data.
- With the hospital's original label for the 4 author corrections, sensitivity is 1.000.

### 3. Where B1 fails: the numeric thresholds (Wallace 2019; Thawani 2021)

Errors per stratum (seed-averaged predictions):

| Stratum | TF-IDF, CV 0–3 | Best encoder (RigoBERTa-Clinical), CV 0–3 | TF-IDF, fold 4 | B0-rules, folds 0–3 (in-sample) |
|---|---|---|---|---|
| 3y: adenoma ≥10 mm only | 14 / 75 | 26 / 75 | 0 / 18 | 3 / 75 |
| 3y: ≥3 adenomas only | 3 / 30 | 5 / 30 | 1 / 8 | 0 / 30 |
| 3y: histology | 2 / 27 | 4 / 27 | 0 / 6 | 0 / 27 |
| 3y: several and large | 1 / 36 | 1 / 36 | 0 / 10 | 0 / 36 |
| NINGUNO: AP with 1–2 small adenomas | 29 / 77 | 23 / 77 | **12 / 19** | 1 / 77 |
| NINGUNO: AP non-neoplastic | 4 / 20 | 3 / 20 | 0 / 5 | 0 / 20 |
| NINGUNO: END only | 0 / 217 | 0 / 217 | 0 / 46 | 0 / 217 |

Almost every error lies on the boundary between "1–2 adenomas <10 mm" and "adenoma ≥10 mm":
the same vocabulary, separated only by a number. Where no number has to be read (normal exams,
several large lesions) B1 is nearly perfect. This supports the pre-registered numeracy hypothesis
and is the case for explicit extraction (B0, M1).

**Shortcut check (`CRIBADO`).** In the selected TF-IDF model (holdout, all seeds) the feature
`cribado` pushes towards `3y` with weight 0.26, rank 162 of 3,383 features (the top 10 weigh
≥ 0.77): a minor contribution, not a driver of the decision. Integrated Gradients for the
encoders (optional) was not run.

### 4. Robustness to typos (same perturbations and seeds as B0; fold 4)

| Typos per report | B0-rules accuracy | B1 (TF-IDF) accuracy | CV-best encoder (RigoBERTa-Clinical) |
|---|---|---|---|
| 0 | 0.973 | 0.884 | 0.893 |
| 1 | 0.936 ± 0.013 | 0.873 ± 0.016 | 0.887 ± 0.008 |
| 3 | 0.848 ± 0.017 | 0.884 ± 0.011 | 0.895 ± 0.007 |
| 5 | 0.838 ± 0.013 | 0.886 ± 0.017 | 0.895 ± 0.004 |

The learned systems degrade much less than the rules, which lose 13 points (all candidates in
`analyze.py --robustness`). At 3–5 typos the learned systems score slightly higher, but within
about 2 SD. The perturbations are synthetic and aimed at exactly the key terms; several typos per
report in those terms is far above what the corpus shows, so this measures sensitivity to typos,
not expected real-world accuracy.

### 5. Temporal validation (train 2022–24 train cases, n = 263 after deduplication; score 2025 train cases, n = 270)

| System | Macro-F1 | AUROC | Sens. 3y | Spec. |
|---|---|---|---|---|
| TF-IDF + LR | 0.843 | 0.949 | 0.750 | 0.922 |
| RigoBERTa-Clinical | 0.848 | 0.950 | 0.769 | 0.916 |

Discrimination holds over time (AUROC 0.95); sensitivity at 0.5 is lower than in CV (0.75–0.77),
partly because 2025 is unseen and the training set is smaller. B0 cannot be validated this way
(its rules saw 2025 cases); its score on these cases (accuracy 0.989) is in-sample.

### 6. Learning curve (4-fold CV inside folds 0–3)

| Training data | TF-IDF macro-F1 / AUROC | RigoBERTa-Clinical macro-F1 / AUROC |
|---|---|---|
| 25 % | 0.779 / 0.917 | 0.773 / 0.905 |
| 50 % | 0.866 / 0.947 | 0.816 / 0.929 |
| 100 % (~280 cases) | 0.881 / 0.953 | 0.856 / 0.950 |

Both curves still rise at 100 %: more labelled cases would help, the encoder more steeply.

### Summary for the paper

1. With 741 labelled cases, a case-level learned classifier reaches AUROC ≈ 0.95 but is clearly
   below explicit rules (fold 4 accuracy 0.884 vs 0.973; McNemar p = 0.006).
2. Its errors are the numeric thresholds (size ≥10 mm, ≥3 adenomas), as the numeracy literature
   predicts, and are mostly over-surveillance.
3. It degrades much less than the rules under synthetic typos in key terms, which motivates
   combining explicit extraction with learned components (M1).
4. Fine-tuned encoders did not beat TF-IDF at this data size; general and clinical Spanish
   encoders were indistinguishable.

### Saved models

`models/holdout/` (all 7 candidates × 3 seeds, trained on folds 0–3) and `models/temporal/`
(TF-IDF and RigoBERTa-Clinical × 3 seeds, trained on 2022–24): 35 GB in total. Local only. Kept in full by decision of the project lead (2026-12-03): every model behind a result reported in the paper is retained.

## How to run (Slurm only; never on the login node)

```bash
sbatch systems/B1_encoder_cls/slurm/download_models.sbatch      # once: models into the scratch HF cache
sbatch systems/B1_encoder_cls/slurm/smoke.sbatch                # one model + TF-IDF, CV fold 0, one seed
sbatch systems/B1_encoder_cls/slurm/grid.sbatch                 # 7 candidates x 3 seeds, MODE=cv4 (default)
python3 systems/B1_encoder_cls/aggregate.py --mode cv4          # seed averaging + selection (login node, stdlib)
python3 systems/eval/evaluate.py --pred systems/B1_encoder_cls/predictions/cv4/<model>_mean.csv --folds 0,1,2,3
```

The jobs use the Hugging Face cache in `/scratch/egrande/huggingface`. `/scratch` is a local disk
of each compute node (checked 2026-12-02), so the download job is run on both DGX nodes
(`allen`, `lovelace`); training jobs then run offline on either and print counts and losses only.

**Where models are kept.** `/scratch` is temporary, so fine-tuned weights are written to
`systems/B1_encoder_cls/models/<mode>/<model>_seed<seed>/` in the project (safetensors +
tokenizer; TF-IDF as a `.pt` file). Only the models that produce reported results are kept:
`holdout` (trained on folds 0–3, scored on fold 4), `temporal` and `final`. The `cv4` and
`curve` models serve only for selection and are not saved (they are reproducible from the seed).
The weights were trained on clinical text: keep them local and never upload them.

## Files

| File | Content |
|---|---|
| `inputs.py` | what text the model reads (shared with B2) |
| `train.py` | training and prediction (PyTorch loop; TF-IDF + LR) |
| `aggregate.py` | seed averaging and the selection rule |
| `slurm/` | `common.sh` (candidates, seeds, cache), download, smoke and grid jobs |
| `predictions/<mode>/` | per-seed CSV (`record_id`, `variant`, `task`, `prob_3y`, `prediction`) and JSON metadata; `*_mean.csv` after aggregation |
| `models/<mode>/` | fine-tuned weights (local only, sensitive) |
| `logs/` | Slurm logs (no text) |

## Deviations

Implementation details changed after the pre-registration, none affecting the design:

| Date | Change | Reason |
|---|---|---|
| 2026-12-02 | Models are saved (`holdout`, `temporal`, `final`) | requested by the project lead, so results can be re-used and inspected |
| 2026-12-02 | One smoke run (CV fold 0 of folds 0–3; `roberta-base-biomedical-clinical-es` and TF-IDF; seed 13) was seen before `prereg_hashes_2026-12-02.txt` was written. No setting was changed afterwards. | the smoke test checked that the pipeline ran |
| 2026-12-02 | The two BSC models ship only `pytorch_model.bin`; their weights are read with `torch.load(weights_only=True)` and loaded into the classification model by hand (`load_model`) | transformers 5.1 refuses `torch.load` with torch < 2.6; the result is the same as `from_pretrained` (new classifier head) |
