# B2 — local LLM deciding from the consensus rules

B2 gives an open-weight LLM, run locally, the case text (END + AP, the same input as B1) and the
rules of the Spanish consensus in the prompt, and asks it for the decision (`3y` vs
`10y_or_screening`). No fine-tuning, no annotated spans: the corpus labels (D26) are used only to
evaluate. It reproduces, with local models and Spanish reports, the direct-decision design of
Acharya 2025 and Kahwagi 2026, and contrasts with Rao 2026 (LLM extraction + rules). Literature:
`docs/related_work/llm_decision/README.md`.

## Pre-registration (frozen 2026-12-04 before the first clinical run; hashes in `prereg_hashes_2026-12-04.txt`)

### Server and software (one environment for every B2 run)

All runs on the **DGX partition** (nodes `allen` and `lovelace`, 8 × NVIDIA A100 40 GB each,
driver 580, Ubuntu 24.04). Varadero (RTX Pro 6000, 96 GB) was the first choice, but on
2026-12-03 another user held all its CPUs for about five days, so B2 moved to the DGX before any
run. Software: the vLLM environment `.venv-qwen-vllm-varadero` (vLLM 0.22.1, torch 2.11.0 + CUDA
13.0) if it runs on the DGX (checked by `slurm/env_check.sbatch`), otherwise a DGX build of the
same versions, recorded here. Weights in bf16 (gpt-oss in its native MXFP4) from
`/scratch/egrande/huggingface`, downloaded on both nodes (local disks). Snapshot commits and
chat-template hashes are recorded per model (*Reproducibility*).

Tensor-parallel size per model (`slurm/common.sh`): MedGemma-27B 2 GPUs; Qwen3.6-27B, Gemma-4-31B,
gpt-oss-120b and ALIA-40b 4 GPUs; Llama-3.3-70B 8 GPUs (a whole node). Qwen3.6 and Gemma 4 are
multimodal: image (and video) inputs are disabled, text only.

### Candidates

| Model | Released | Size | A100s | Thinking control | Why |
|---|---|---|---|---|---|
| `Qwen/Qwen3.6-27B` | Apr 2026 | 28B dense (+ vision encoder, disabled) | 4 | `enable_thinking` on/off | strongest self-reported general reasoning among models that fit; newer than all cited studies |
| `google/gemma-4-31B-it` | Mar 2026 | 31B dense | 4 | configurable (verified in smoke test) | successor of the family selected in Rao 2026 |
| `openai/gpt-oss-120b` | Aug 2025 | 117B MoE (MXFP4) | 4 | reasoning effort low / medium | open reasoning model from another family |
| `BSC-LT/ALIA-40b-instruct-2606` | Jun 2026 | 40B | 4 | none | post-trained mainly on Spanish (and co-official languages); Builtjes 2025 found native-language input better than translation |
| `meta-llama/Llama-3.3-70B-Instruct` | Nov 2024 | 70B | 8 | none | best model in Builtjes 2025; links the results to the cited studies |
| `google/medgemma-27b-text-it` | May 2025 | 27B | 2 | none | medical model; tests Dorfner 2025 (medical LLMs below general ones). Included once access is granted |

General benchmark figures are the developers' own (model cards); they guided the choice of
candidates only. Selection is made on our development data.

### Thinking controls (verified in the load test with a non-clinical prompt)

| Model | Control used | Verified |
|---|---|---|
| Qwen3.6-27B | `enable_thinking` on / off | pending (load test queued) |
| Gemma-4-31B | `enable_thinking` on / off | yes: 112 vs 21 output tokens |
| gpt-oss-120b | `reasoning_effort` medium ("on") / low ("off"); it always reasons | yes: 96 vs 32 tokens |
| ALIA-40b, MedGemma-27b, Llama-3.3-70B | none (`na`) | yes: the switch has no effect (identical outputs) |

Stage 1 therefore runs 3 prompt types × {off, on} for Qwen3.6, Gemma 4 and gpt-oss, and 3 prompt
types for the others: 27 configurations. The decision line is the last `DECISIÓN:` in the output,
so thinking text before it (Gemma's channel, gpt-oss's analysis) does not interfere.

### Prompt (v1, frozen; no revisions)

- `prompts/rules_es.md`: the consensus rules as written in the Spanish guideline (§3, §8, §9),
  condensed; the endoscopist's recommendation is to be ignored (guideline §7.4).
- Input: `systems/B1_encoder_cls/inputs.py` (END Informe–Conclusiones, AP Diagnóstico), in
  Spanish, not translated (Builtjes 2025).
- Three prompt types (Sivarajkumar 2024):
  - `direct`: rules + case, answer only `DECISIÓN: 3_AÑOS | CRIBADO` (`prompts/output_direct.md`);
  - `steps`: rules + case + structured chain of thought (list lesions → histology → rules) ending
    in the decision line (`prompts/output_steps.md`; Wei 2022);
  - `steps_fewshot`: `steps` plus five public worked examples of the guideline (§11.2, 11.3, 11.5,
    11.7, 11.9; all fixed-train cases) with hand-written step answers
    (`prompts/fewshot_steps_es.json`).
- Reasoning in free text, decision on a fixed last line, no JSON constraint (Tam 2024).
- Two formats with the same content (Sclar 2024): A = rules in the system turn, case with
  Markdown headings; B = one user turn, case first, plain labels. Format A is the default.

**Prompt-iteration policy: none.** The prompt files above are frozen as v1 before the first
clinical run (hashes recorded). Raw outputs may be read locally for the error analysis after
scoring, never to change the prompt. Any later change would be a v2 with no honest estimate
except the test run.

### Stages

| Stage | Cases | What | Decoding |
|---|---|---|---|
| 1. Screening | train folds 0–3 (482) | every model × prompt type, format A, thinking on and off where the model has a real switch | greedy (temperature 0), k = 1 |
| 2. Selected configuration | folds 0–3 | the stage-1 winner with self-consistency, and the same with format B (sensitivity range) | k = 5, temperature 0.7, top-p 0.95 (Wang 2023) |
| 3. Held-out estimate | train fold 4 (112), **once** | the selected configuration (k = 5, format A), clean and with B0's typo perturbations; each model's best stage-1 configuration at k = 1 as descriptive results | as above |
| Test | test split, `--final` | only when B0, B1 and B2 are all frozen | as stage 3 |

**Selection criterion (stage 1):** macro-F1 on folds 0–3 with the corpus labels. Ties within
0.005 broken by lower parse-failure rate, then fewer output tokens per case, then the smaller
model. **Exclusion:** a configuration whose parse-failure rate (no decision line) exceeds 2 % is
not eligible. Unparsed outputs count as `cannot_determine` (scored as `3y`, reported).

`max_tokens`: 1,024 (`direct`), 4,096 (`steps` without thinking), 8,192 (thinking on);
context 16,384 tokens.

**Probability for AUROC/Brier:** the share of `3y` votes among valid samples (k = 5). Verbalised
confidence is not used: it is over-confident (Xiong 2024) and did not separate right from wrong
in Rao 2026.

### Analyses (same as B0/B1 where possible)

- Fold 4: sensitivity, specificity, PPV, NPV, accuracy, κ, macro-F1, AUROC, Brier
  (`systems/eval/evaluate.py`); exact McNemar against B0-rules and B1.
- Errors per stratum; cases with 4 or more lesions (Acharya 2025), using the lesion count
  extracted by B0-rules as a proxy; error direction (under- vs over-surveillance; Rao 2026).
- Robustness: B0's typo perturbations on fold 4 (`systems/B0_rules/robustness.py`).
- Thinking on vs off; prompt type; format A vs B (range).
- Parse failures, output tokens and time per case.
- Expected errors by design: `[case]` and `[case]` (large lesions left for later resection;
  guideline §9.2 gives 10y, the label is 3y; O9/D26). They are counted as errors and flagged as
  rule–label disagreements, not LLM failures.

### Compute estimate

Stage 1: about 25 configurations × 482 cases. Input ≈ 2–4 k tokens per case (prefix-cached
rules); output ≈ 10 (`direct`), 300–600 (`steps`), 1–3 k (thinking) tokens. Roughly 2–10 min per
configuration plus 3–5 min per model load: **about 4–6 GPU-hours**, one model at a time, one GPU
(Llama: two). Stages 2–3: about 2–3 GPU-hours (fold-4 robustness is 25 × 112 × 5 generations).

### Data governance and outputs

Everything runs on varadero; nothing leaves the cluster. `predictions/<cases>/<config>.csv`
holds `record_id`, votes, `prob_3y` and the decision (one row per case; robustness rows in
`*_robustness.csv`); `*.json` holds settings and counts. Generated text, which repeats clinical
content, is kept in `raw/` (local, sensitive, never uploaded). Slurm logs hold counts only.

### Reproducibility

Recorded per run: vLLM, torch and CUDA versions; model snapshot commit; chat-template hash;
sampling parameters and seeds (`--seed 0`); prompt-file hashes (`prereg_hashes_*.txt`).

## Files

| File | Content |
|---|---|
| `prompts/` | rules, output instructions, few-shot step answers (v1, frozen) |
| `run.py` | inference with vLLM (stages 1–3, test with `--final`) |
| `smoke_load.py` | load test with a non-clinical prompt; checks thinking controls and chat templates |
| `slurm/` | `common.sh` (varadero environment), download, smoke and run jobs |
| `predictions/`, `raw/`, `logs/` | outputs (see above) |

## Running stages 2 and 3

`slurm/launch_stages23.sbatch` (submitted with `--dependency=afterok` on the last stage-1 jobs) runs `launch_stages23.py`: it stops unless all 27 stage-1 configurations exist, applies `select_stage1.py` (the pre-registered rule) and submits stage 2 (selected configuration, k = 5, formats A and B, folds 0–3) and stage 3 (selected configuration, k = 5, format A, evaluation fold with typo perturbations; each model's best stage-1 configuration at k = 1, descriptive). The selection and job IDs are written to `predictions/STAGE1_SELECTION.txt`. Stages 2 and 3 run in parallel because no stage-2 result feeds a stage-3 choice.

## Results

**Stage 1 (folds 0–3, 482 cases, greedy):** 27 configurations, no parse failure above 2 %. Selected: Gemma-4-31B, `steps`, thinking off (macro-F1 0.993; FN 3, FP 0; 221 output tokens per case). Best per model: Qwen3.6 0.991 (`steps`, thinking on, 2,055 tokens), gpt-oss 0.986 (`direct`, medium effort), MedGemma 0.975 (`steps_fewshot`), Llama-3.3 0.975 (`steps`), ALIA 0.818 (`direct`; FN 4, FP 82). Full table: `predictions/STAGE1_SELECTION.txt`. The three errors of the selected configuration are the two lesions left for later resection (guideline vs recorded label, O9/D26) and one spreadsheet error (D21).

**Stage 2 (folds 0–3):** k = 5, format A: macro-F1 0.993 (FN 3, FP 0; AUROC 0.991, Brier 0.006), identical decisions to k = 1. Format B: 0.979 (FN 7, FP 2; AUROC 0.985).

**Stage 3 (fold 4, 112 cases, once):** selected configuration (k = 5, format A): 42/42 three-year and 70/70 return-to-screening (sensitivity and specificity 1.000; 95 % CI 0.916–1.000 and 0.948–1.000); exact McNemar vs B0-rules 3/0, p = 0.25; vs B1 TF-IDF 13/0, p = 0.0002. With 1–5 typos per report (5 seeds per level), no decision changed (0/112 at every level). Descriptive, best stage-1 configuration per model at k = 1: Gemma, gpt-oss and MedGemma 112/112; Qwen3.6 112/112 with its second-ranked configuration (`direct`, thinking on; see Deviations), best configuration pending (job 134595); ALIA macro-F1 0.812 (FN 0, FP 21); Llama-3.3 pending (8-GPU job 133946).

**Test (147 cases, once, 2026-12-07):** 52/52 and 95/95 (sensitivity 1.000 [0.931–1.000], specificity 1.000 [0.961–1.000]); details in `systems/final_eval/README.md`.

## Deviations

1. **Descriptive fold-4 run for Qwen3.6 (2026-12-07).** `slurm/stages23_bundle.sbatch` ran Qwen3.6's second-ranked stage-1 configuration (`direct`, thinking on; macro-F1 0.988) instead of its best (`steps`, thinking on; 0.991, as listed in `predictions/STAGE1_SELECTION.txt`), a transcription error in the job script. It affects only a descriptive result, not the selected configuration or the test. The correct configuration was run afterwards (`slurm/stage3_qwen_best.sbatch`, job 134595); both are reported.
2. **Few-shot examples and fold 4 (noted 2026-12-07).** Two of the five guideline worked examples in `prompts/fewshot_steps_es.json` (§11.7 and §11.9) are edited excerpts of fold-4 cases (guideline cases are kept in the development partition, `fixed_train = guideline_example`, but not out of fold 4). The descriptive fold-4 result of MedGemma (`steps_fewshot`) therefore includes two cases whose excerpts are in its prompt; stage-1 scores of few-shot configurations likewise include their own source cases in folds 0–3. The selected configuration (`steps`, no examples) and the test split are unaffected. Footnoted in the paper's supplementary Table S7.
