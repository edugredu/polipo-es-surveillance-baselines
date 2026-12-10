#!/usr/bin/env python3
"""Load one candidate LLM with vLLM on varadero and answer a trivial NON-clinical question, with and
without thinking, to check that the vLLM build supports it. Prints the answer and timings only.
Usage (inside a Slurm job): python smoke_load.py MODEL TP
"""
import sys, time
from vllm import LLM, SamplingParams

MM_OFF = {"gemma-4": {"image": 0}, "qwen3.6": {"image": 0, "video": 0}}  # multimodal models: text only


def mm_kwargs(model):
    for key, limits in MM_OFF.items():
        if key in model.lower():
            return {"limit_mm_per_prompt": limits}
    return {}


def main():
    model, tp = sys.argv[1], int(sys.argv[2])
    t0 = time.time()
    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=8192, gpu_memory_utilization=0.88,
              trust_remote_code=False, seed=0, **mm_kwargs(model))
    tmpl = llm.get_tokenizer().chat_template or ""
    import hashlib
    print("chat_template_sha256", hashlib.sha256(tmpl.encode()).hexdigest()[:16], "has_system_role", "system" in tmpl,
          "mentions_enable_thinking", "enable_thinking" in tmpl, "mentions_reasoning_effort", "reasoning_effort" in tmpl, flush=True)
    print(f"loaded {model} tp={tp} in {time.time() - t0:.0f}s", flush=True)
    msgs = [[{"role": "user", "content": "¿Cuántos son 12 más 7? Termina con una línea 'RESPUESTA: <número>'."}]]
    variants = [("default", {}), ("thinking_on", {"enable_thinking": True}), ("thinking_off", {"enable_thinking": False})]
    if "gpt-oss" in model:
        variants = [("default", {}), ("effort_low", {"reasoning_effort": "low"}), ("effort_medium", {"reasoning_effort": "medium"})]
    for label, kw in variants:
        try:
            t = time.time()
            out = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=1024), chat_template_kwargs=kw or None)
            txt = out[0].outputs[0].text
            print(f"[{label}] {time.time() - t:.1f}s tokens={len(out[0].outputs[0].token_ids)} tail={txt[-80:]!r}", flush=True)
        except Exception as e:
            print(f"[{label}] FAIL {type(e).__name__}: {str(e)[:160]}", flush=True)


if __name__ == "__main__":  # required: vLLM spawns worker processes for tensor parallelism
    main()
