# Surveillance recommendations from Spanish colonoscopy and pathology reports

Code, prompts and analysis plans for the paper *Classifying post-polypectomy surveillance
recommendations from Spanish-language colonoscopy and pathology reports* (submitted to the
International Journal of Medical Informatics).

The study compares three ways of assigning three-year surveillance colonoscopy or return to
screening under the Spanish post-polypectomy consensus:

| System | Folder | Paper section |
|---|---|---|
| Guideline-based rules (extraction + deterministic consensus) | `systems/B0_rules/` | 2.4 |
| Supervised text classifiers (TF-IDF logistic regression, six fine-tuned encoders) | `systems/B1_encoder_cls/` | 2.5 |
| Locally hosted open-weight language models (vLLM) | `systems/B2_llm_direct/` | 2.6 |

## Data

**The clinical reports, the reference labels, the data split and all model outputs are not
included and cannot be shared.** They belong to a private institutional dataset of the Hospital
General Universitario Dr. Balmis (Alicante, Spain); their use was approved by the hospital's
research ethics committee (reference 2025-066). Models trained on these reports are not released
for the same reason.

For the same reason, two items are withheld from this repository:

- the five worked examples of the few-shot prompt (`systems/B2_llm_direct/prompts/fewshot_steps_es.json`),
  which are edited excerpts of patient reports; its hash is still listed in the pre-registration
  file so that the frozen version can be verified on the institutional copy;
- the case identifiers used by the split script (`private/`, see `private/README.md`).

Case identifiers and report excerpts in the documentation have been replaced by `[case]` and
`[report excerpt omitted]`.

The code expects the following layout, relative to the repository root:

```
Datos/corpus/corpus.csv            one row per case: identifier, label, pathology availability, year, ...
Datos/corpus/END/<id>-END.txt      colonoscopy report
Datos/corpus/AP/<id>-AP.txt        pathology report (when available)
systems/splits/splits_v1.csv       partition of each case (test, development fold 0-4)
docs/corpus_adjudication.csv       label corrections
```

## Layout

```
systems/
  B0_rules/          rule-based extraction and consensus engine; ablation, typo robustness, extraction check
  B1_encoder_cls/    supervised classifiers (train.py), aggregation and analysis; Slurm jobs
  B2_llm_direct/     language-model runs (run.py), stage-1 selection, prompts, Slurm jobs
  eval/              metrics: sensitivity, specificity, predictive values, Wilson intervals, McNemar
  final_eval/        frozen-code check and single scoring of the test set
  splits/            split script (stratified, near-duplicate groups kept together)
preannotation/       shared consensus engine (derive_surveillance_decision_v1_6.py) and AP extractor
requirements/        pinned environments for the encoders (encoders.txt) and vLLM (llm_vllm.txt)
private/             not published: case identifiers needed by the split script
```

Each `systems/*/README.md` describes the corresponding system and, for the supervised classifiers
and the language models, the analysis plan that was fixed before the experiments.

## Pre-registered files

The analysis plans were fixed before the corresponding experiments, and the SHA-256 hashes of the
code and prompt files were recorded:

- `systems/B1_encoder_cls/prereg_hashes_2026-12-02.txt` (supervised classifiers)
- `systems/B2_llm_direct/prereg_hashes_2026-12-04.txt` (language models)

The published files are unmodified copies, so their hashes can be checked with
`sha256sum -c <file>` from the repository root (the few-shot example file is withheld, see above).

## Environment

- Rules, metrics and the split script: Python 3 standard library only.
- Supervised classifiers: `requirements/encoders.txt` (PyTorch with CUDA; one NVIDIA A100 40 GB per job).
- Language models: `requirements/llm_vllm.txt` (vLLM 0.22.1; two to eight NVIDIA A100 40 GB GPUs per model).

The Slurm scripts were written for the cluster used in the study; directories and the virtual
environment can be overridden with the variables `SLURM_SUBMIT_DIR`, `SCRATCH_ROOT` and `VENV`.

## Reproducing the analyses

With the data in place, from the repository root:

```bash
python3 systems/B0_rules/rules.py --out <predictions.csv>          # rule-based system
sbatch systems/B1_encoder_cls/slurm/final_tfidf.sbatch               # selected supervised classifier
sbatch systems/B2_llm_direct/slurm/run.sbatch                        # language models (see README for variables)
bash systems/final_eval/check_frozen.sh                              # verify frozen code before scoring
bash systems/final_eval/score.sh                                     # score the test set once
```

## Licence

The code and prompts are released under the MIT Licence (see `LICENSE`). The licence does not cover the clinical data, which are not part of this repository.

## Citation

[To be added after publication.]
