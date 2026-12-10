#!/usr/bin/env python3
"""Applies the pre-registered stage-1 selection and submits stages 2 and 3 (README.md).

Runs after all stage-1 jobs have finished (submitted by slurm/launch_stages23.sbatch with an
afterok dependency). Stops if any of the 27 stage-1 configurations is missing. Submits:
  stage 2: the selected configuration, k = 5, prompt formats A and B, folds 0-3;
  stage 3: the selected configuration, k = 5, format A, evaluation fold, with typo perturbations;
           each model's best stage-1 configuration, k = 1, evaluation fold (descriptive).
Writes the selection and the submitted job IDs to predictions/STAGE1_SELECTION.txt.
"""
import csv, json, pathlib, re, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {"Qwen3.6-27B": "Qwen/Qwen3.6-27B", "gemma-4-31B-it": "google/gemma-4-31B-it",
          "gpt-oss-120b": "openai/gpt-oss-120b", "ALIA-40b-instruct-2606": "BSC-LT/ALIA-40b-instruct-2606",
          "Llama-3.3-70B-Instruct": "meta-llama/Llama-3.3-70B-Instruct", "medgemma-27b-text-it": "google/medgemma-27b-text-it"}
TP = {"Qwen/Qwen3.6-27B": 4, "google/medgemma-27b-text-it": 2, "google/gemma-4-31B-it": 4, "openai/gpt-oss-120b": 4,
      "BSC-LT/ALIA-40b-instruct-2606": 4, "meta-llama/Llama-3.3-70B-Instruct": 8}
EXPECTED = 27

cfgs = sorted((HERE / "predictions/dev").glob("*__fmtA__*__k1.csv"))
if len(cfgs) != EXPECTED:
    sys.exit(f"stage 1 incomplete: {len(cfgs)} of {EXPECTED} configurations; nothing submitted")
out = subprocess.run([sys.executable, str(HERE / "select_stage1.py")], capture_output=True, text=True, check=True).stdout
table = out
sel = re.search(r"selection \(pre-registered\): (\S+)", out).group(1)
best_per_model = {}
for line in out.splitlines()[1:]:
    parts = line.split()
    if not parts or "__" not in parts[0]:
        continue
    model = parts[0].split("__")[0]
    parse = float(parts[6].rstrip("%")) / 100
    if model not in best_per_model and parse <= 0.02:   # table is sorted by macro-F1
        best_per_model[model] = parts[0]


def parts_of(cfg):
    m, prompt, fmt, think, k = cfg.split("__")
    return MODELS[m], prompt, think.replace("think-", "")


def submit(model, prompt, think, cases, samples, extra, name):
    tp = TP[model]
    env = dict(__import__("os").environ, MODEL=model, PROMPTS=prompt, THINKING=think, CASES=cases,
               SAMPLES=str(samples), EXTRA=extra)
    r = subprocess.run(["sbatch", "--parsable", "--export=ALL", f"--gres=gpu:a100-40gb:{tp}",
                        f"--cpus-per-task={tp * 4}", f"--job-name={name}", "systems/B2_llm_direct/slurm/run.sbatch"],
                       capture_output=True, text=True, cwd=ROOT, env=env, check=True)
    return r.stdout.strip()


model, prompt, think = parts_of(sel)
jobs = {}
jobs["stage2_k5_fmtA"] = submit(model, prompt, think, "dev", 5, "", "b2s2_A")
jobs["stage2_k5_fmtB"] = submit(model, prompt, think, "dev", 5, "--format B", "b2s2_B")
jobs["stage3_selected_k5_robust"] = submit(model, prompt, think, "holdout", 5, "--robustness", "b2s3_sel")
for m, cfg in best_per_model.items():
    mm, pp, tt = parts_of(cfg)
    jobs[f"stage3_best_{m}_k1"] = submit(mm, pp, tt, "holdout", 1, "", "b2s3_" + m[:8])
(HERE / "predictions/STAGE1_SELECTION.txt").write_text(
    f"Stage-1 selection (pre-registered rule, select_stage1.py): {sel}\n\n{table}\n"
    f"Best configuration per model (descriptive, fold 4 at k=1): {json.dumps(best_per_model, indent=1)}\n"
    f"Submitted jobs: {json.dumps(jobs, indent=1)}\n")
print("selected", sel); print(json.dumps(jobs, indent=1))
