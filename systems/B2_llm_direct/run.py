#!/usr/bin/env python3
"""B2: a local LLM (vLLM, varadero) decides 3y vs 10y_or_screening from the case text and the
consensus rules in the prompt. No fine-tuning, no annotated spans. Design: README.md.

Runs inside a Slurm job on varadero only. Writes record IDs, votes and probabilities to
`predictions/`; the generated text (which repeats clinical content) goes to `raw/` (local,
sensitive, never uploaded); the log gets counts only.

Usage: python run.py --model M --tp 1 --prompt steps --thinking off --samples 5 --cases dev
  --cases dev       train folds 0-3 (development and selection)
  --cases holdout   train fold 4 (scored once per frozen configuration; --robustness adds typos)
  --cases test      the test split (requires --final)
"""
import argparse, collections, csv, json, pathlib, random, re, sys, time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "systems/B1_encoder_cls"))
sys.path.insert(0, str(ROOT / "preannotation"))
sys.path.insert(0, str(ROOT / "systems/B0_rules"))
from inputs import case_input, _read  # noqa: E402  (same text as B1)

SPLITS = ROOT / "systems/splits/splits_v1.csv"
MM_OFF = {"gemma-4": {"image": 0}, "qwen3.6": {"image": 0, "video": 0}}  # multimodal models: text only


def mm_kwargs(model):
    for key, limits in MM_OFF.items():
        if key in model.lower():
            return {"limit_mm_per_prompt": limits}
    return {}

PROMPTS = HERE / "prompts"
DECISION = re.compile(r"DECISI[OÓ]N\s*:\s*\**\s*(3[_ ]?A[ÑN]OS|CRIBADO)", re.I)
# Few-shot demonstrations: public worked examples of the guideline (§11), all fixed-train cases.
FEWSHOT_TITLES = ("11.2", "11.3", "11.5", "11.7", "11.9")


def fewshot():
    from extraction_check import GUIDE, excerpts
    from derive_surveillance_decision_v1_6 import parse_guideline_examples
    md = GUIDE.read_text(encoding="utf-8")
    steps = json.loads((PROMPTS / "fewshot_steps_es.json").read_text(encoding="utf-8"))
    out = []
    for (title, _, label, trig), (end, ap) in zip(parse_guideline_examples(md), excerpts(md)):
        key = title.split(" ")[0]
        if key in FEWSHOT_TITLES and " / " not in title:
            answer = steps[key]
            assert answer.strip().endswith("3_AÑOS" if label == "3y" else "CRIBADO"), key
            out.append((end, ap, answer))
    return out


def case_block(end, ap, fmt):
    if fmt == "A":
        return f"### Informe de endoscopia (END)\n{end}\n\n### Informe de anatomía patológica (AP)\n{ap or '(no hay AP)'}"
    return f"ENDOSCOPIA: {end}\nANATOMÍA PATOLÓGICA: {ap or 'no hay informe'}"


def messages(end, ap, prompt, fmt, shots, system_ok=True):
    rules = (PROMPTS / "rules_es.md").read_text(encoding="utf-8")
    out_instr = (PROMPTS / ("output_direct.md" if prompt == "direct" else "output_steps.md")).read_text(encoding="utf-8")
    demo = ""
    if prompt == "steps_fewshot":
        parts = []
        for k, (e, a, answer) in enumerate(shots, 1):
            parts.append(f"Ejemplo {k}\n{case_block(e, a, fmt)}\n\nRespuesta:\n{answer}")
        demo = "## Ejemplos resueltos\n\n" + "\n\n".join(parts) + "\n\n"
    case = "## Caso a decidir\n\n" + case_block(end, ap, fmt)
    if fmt == "A":
        sys_msg, user = rules, demo + case + "\n\n" + out_instr
    else:  # format B: everything in one user turn, case first, rules after
        sys_msg, user = None, case + "\n\n" + rules + "\n\n" + demo + out_instr
    if sys_msg and system_ok:
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
    return [{"role": "user", "content": (sys_msg + "\n\n" if sys_msg else "") + user}]


def parse(text):
    hits = DECISION.findall(text)
    if not hits:
        return None
    return "3y" if hits[-1].upper().startswith("3") else "10y_or_screening"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--prompt", required=True, help="comma list of: direct, steps, steps_fewshot")
    ap.add_argument("--format", choices=["A", "B"], default="A")
    ap.add_argument("--thinking", default="na", help="comma list of: on, off, na")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, help="default: 1024 direct, 4096 steps, 8192 with thinking on")
    ap.add_argument("--cases", choices=["dev", "holdout", "test"], required=True)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cases == "test" and not a.final:
        sys.exit("The test split is predicted once, after every choice is frozen. Add --final.")
    prompts = a.prompt.split(","); thinks = a.thinking.split(",")
    assert set(prompts) <= {"direct", "steps", "steps_fewshot"} and set(thinks) <= {"on", "off", "na"}
    sp = {r["record_id"]: r for r in csv.DictReader(open(SPLITS, encoding="utf-8"))}
    if a.cases == "dev":
        ids = sorted(i for i, r in sp.items() if r["split"] == "train" and r["cv_fold"] in "0123")
    elif a.cases == "holdout":
        ids = sorted(i for i, r in sp.items() if r["split"] == "train" and r["cv_fold"] == "4")
    else:
        ids = sorted(i for i, r in sp.items() if r["split"] == "test")
    combos = []
    for pr in prompts:
        for th in thinks:
            tag = f"{a.model.split('/')[-1]}__{pr}__fmt{a.format}__think-{th}__k{a.samples}"
            out_csv = HERE / "predictions" / a.cases / f"{tag}.csv"
            if out_csv.exists():
                print(f"skip {tag}: exists", flush=True)
                continue
            combos.append((pr, th, tag, out_csv))
    if not combos:
        return

    readers = {"clean": _read}
    if a.robustness and a.cases == "holdout":
        from robustness import perturb, SEEDS, LEVELS
        for lv in LEVELS:
            for sd in SEEDS:
                cache = {}

                def pread(rid, kind, sd=sd, lv=lv, cache=cache):
                    if (rid, kind) not in cache:
                        cache[(rid, kind)] = perturb(_read(rid, kind), lv, random.Random(f"{sd}-{lv}-{rid}-{kind}"))
                    return cache[(rid, kind)]
                readers[f"typo{lv}_seed{sd}"] = pread

    import vllm, torch
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=16384, gpu_memory_utilization=0.88, seed=a.seed,
              **mm_kwargs(a.model))  # text only
    tok = llm.get_tokenizer()
    template = getattr(tok, "chat_template", "") or ""
    system_ok = "system" in template
    env = {"vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0), "tp": a.tp,
           "chat_template_sha256": __import__("hashlib").sha256(template.encode()).hexdigest()[:16],
           "load_s": round(time.time() - t0)}
    print(json.dumps(env), flush=True)
    for pr, th, tag, out_csv in combos:
        t1 = time.time()
        raw = HERE / "raw" / a.cases / f"{tag}.jsonl"
        for p in (out_csv, raw):
            p.parent.mkdir(parents=True, exist_ok=True)
        kw = None
        if th != "na":
            kw = {"enable_thinking": th == "on"}
            if "gpt-oss" in a.model:  # gpt-oss: reasoning effort instead of an on/off switch
                kw = {"reasoning_effort": "medium" if th == "on" else "low"}
        max_tokens = a.max_tokens or (8192 if th == "on" else 1024 if pr == "direct" else 4096)
        shots = fewshot() if pr == "steps_fewshot" else []
        greedy = a.samples == 1
        sampling = SamplingParams(n=a.samples, temperature=0.0 if greedy else a.temperature,
                                  top_p=1.0 if greedy else 0.95, max_tokens=max_tokens, seed=a.seed)
        rows, stats = [], collections.Counter()
        with open(raw, "w", encoding="utf-8") as fraw:
            for variant, rd in readers.items():
                convs = [messages(*case_input(i, rd), pr, a.format, shots, system_ok) for i in ids]
                outs = llm.chat(convs, sampling, chat_template_kwargs=kw, use_tqdm=False)
                for i, o in zip(ids, outs):
                    votes = [parse(c.text) for c in o.outputs]
                    stats["parse_fail"] += sum(v is None for v in votes)
                    stats["truncated"] += sum(c.finish_reason == "length" for c in o.outputs)
                    stats["generations"] += len(votes)
                    stats["output_tokens"] += sum(len(c.token_ids) for c in o.outputs)
                    valid = [v for v in votes if v]
                    p3 = sum(v == "3y" for v in valid) / len(valid) if valid else 1.0
                    pred = ("3y" if p3 >= 0.5 else "10y_or_screening") if valid else "cannot_determine"
                    rows.append({"record_id": i, "variant": variant, "prob_3y": f"{p3:.3f}", "prediction": pred,
                                 "votes_3y": sum(v == "3y" for v in valid), "votes_valid": len(valid)})
                    fraw.write(json.dumps({"record_id": i, "variant": variant, "outputs": [c.text for c in o.outputs]},
                                          ensure_ascii=False) + "\n")
        clean = [r for r in rows if r["variant"] == "clean"]
        with open(out_csv, "w", encoding="utf-8", newline="") as f:  # one row per case: evaluate.py-compatible
            w = csv.DictWriter(f, fieldnames=list(clean[0])); w.writeheader(); w.writerows(clean)
        typo = [r for r in rows if r["variant"] != "clean"]
        if typo:
            with open(out_csv.with_name(out_csv.stem + "_robustness.csv"), "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(typo[0])); w.writeheader(); w.writerows(typo)
        meta = {"model": a.model, "prompt": pr, "thinking": th, "format": a.format, "samples": a.samples,
                "temperature": 0.0 if greedy else a.temperature, "max_tokens": max_tokens, "seed": a.seed,
                "cases": a.cases, "n_cases": len(ids), "system_role": system_ok, "fewshot": len(shots),
                "chat_template_kwargs": kw, "elapsed_s": round(time.time() - t1), **env, **stats}
        out_csv.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(f"[{tag}] {json.dumps({k: meta[k] for k in ('elapsed_s', 'parse_fail', 'truncated', 'generations', 'output_tokens')})}",
              flush=True)


if __name__ == "__main__":
    main()
