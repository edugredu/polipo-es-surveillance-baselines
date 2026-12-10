#!/usr/bin/env python3
"""B1: fine-tuned encoder (or TF-IDF + logistic regression) mapping a case to the label.

Runs on a Slurm GPU node (`slurm/*.sbatch`), never on the login node. Design and hyperparameters
are pre-registered in README.md. Writes record IDs, probabilities and metrics only; never report
text, never model weights.

Modes (cases from systems/splits/splits_v1.csv; labels from the corpus, D26):
  cv4        4-fold CV inside train folds 0-3 (model selection): for k in 0..3, train on the other
             three folds, predict fold k.
  holdout    train on folds 0-3, predict fold 4 (honest pre-test estimate, same cases as B0);
             with --robustness also predicts fold 4 under the B0 typo perturbations.
  temporal   train on the train cases of 2022-2024, predict the train cases of 2025.
  curve      learning curve: cv4 with a fraction (--fraction) of each training set.
  final      train on all train cases, predict the test split (requires --final).

Usage: python train.py --model MODEL --mode cv4 --seed 13 --out-dir systems/B1_encoder_cls/predictions
"""
import argparse, csv, json, math, pathlib, random, re, sys, time, unicodedata, collections

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from inputs import case_input, _read  # noqa: E402

SPLITS = ROOT / "systems/splits/splits_v1.csv"
MODELS = HERE / "models"          # fine-tuned weights live in the project, never in /scratch (wiped)
SAVE_MODES = ("holdout", "temporal", "final")  # cv4/curve models are selection-only and not kept
TOKENIZER_OF = {"IIC/RigoBERTa-2.0": "FacebookAI/xlm-roberta-large"}  # model card: uses the XLM-R tokenizer
HP = {"base": dict(lr=2e-5), "large": dict(lr=1e-5)}
EPOCHS, BATCH, WARMUP, WD, MAXLEN, CLIP = 10, 16, 0.10, 0.01, 512, 1.0


def load_cases():
    rows = list(csv.DictReader(open(SPLITS, encoding="utf-8")))
    for r in rows:
        r["y"] = 1 if r["label"] == "3 AÑOS" else 0
    return {r["record_id"]: r for r in rows}


def dedup(ids, cases):
    """One case per near-duplicate group in a training set (splits README)."""
    seen, out = set(), []
    for i in sorted(ids):
        g = cases[i]["group"]
        if g not in seen:
            seen.add(g); out.append(i)
    return out


def tasks(mode, cases, fraction, seed):
    """List of (name, train_ids, eval_ids)."""
    train = [i for i, r in cases.items() if r["split"] == "train"]
    f = lambda ks: [i for i in train if cases[i]["cv_fold"] in ks]
    if mode in ("cv4", "curve"):
        out = []
        for k in "0123":
            tr = f({"0", "1", "2", "3"} - {k})
            if mode == "curve":
                rng = random.Random(f"{seed}-{k}-{fraction}")
                tr = sorted(rng.sample(sorted(tr), max(1, round(fraction * len(tr)))))
            out.append((f"fold{k}", tr, f({k})))
        return out
    if mode == "holdout":
        return [("fold4", f({"0", "1", "2", "3"}), f({"4"}))]
    if mode == "temporal":
        return [("2025", [i for i in train if cases[i]["year"] != "2025"], [i for i in train if cases[i]["year"] == "2025"])]
    if mode == "final":
        return [("test", train, [i for i, r in cases.items() if r["split"] == "test"])]
    raise ValueError(mode)


# ----------------------------------------------------------------------------- TF-IDF + LR
def tfidf_lr(train_ids, eval_ids, cases, read, seed, device):
    """Word 1-2 grams, accent-folded lower case, min_df 2, sublinear tf, L2-normalised;
    L2-regularised logistic regression (C = 1) fitted with L-BFGS."""
    import torch
    fold = lambda s: "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")

    def feats(i):
        e, a = case_input(i, read)
        toks = re.findall(r"\w+", fold(e + " " + a))
        return collections.Counter(toks + [f"{x}_{y}" for x, y in zip(toks, toks[1:])])
    tr = {i: feats(i) for i in train_ids}
    df = collections.Counter(t for c in tr.values() for t in c)
    vocab = {t: k for k, t in enumerate(sorted(t for t, n in df.items() if n >= 2))}
    idf = torch.tensor([math.log((1 + len(tr)) / (1 + df[t])) + 1 for t in sorted(vocab, key=vocab.get)])

    def mat(ids, cache=None):
        X = torch.zeros(len(ids), len(vocab))
        for r, i in enumerate(ids):
            for t, n in (cache[i] if cache else feats(i)).items():
                if t in vocab:
                    X[r, vocab[t]] = 1 + math.log(n)
        X = X * idf
        return X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    torch.manual_seed(seed)
    X, y = mat(train_ids, tr).to(device), torch.tensor([cases[i]["y"] for i in train_ids], dtype=torch.float32, device=device)
    w = torch.zeros(X.shape[1], device=device, requires_grad=True); b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y, reduction="sum") + 0.5 * (w @ w)
        loss.backward()
        return loss
    opt.step(closure)
    Xe = mat(eval_ids).to(device)
    model = {"vocab": vocab, "idf": idf, "w": w.detach().cpu(), "b": b.detach().cpu()}
    return torch.sigmoid(Xe @ w + b).detach().cpu().tolist(), {"vocab": len(vocab)}, model


# ----------------------------------------------------------------------------- encoder
def load_model(model_name):
    """from_pretrained, or, for repositories that only ship `pytorch_model.bin` (the BSC models),
    the same thing done by hand: transformers 5.1 refuses torch.load with torch < 2.6, so the
    state dict is read with torch.load(weights_only=True) and loaded into a fresh classification
    model (the classifier head is newly initialised either way)."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification
    try:
        return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2), {"loaded": "from_pretrained"}
    except ValueError as e:
        if "torch.load" not in str(e):
            raise
    from huggingface_hub import hf_hub_download
    model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(model_name, num_labels=2))
    sd = torch.load(hf_hub_download(model_name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("classifier") and "position_ids" not in k]
    if bad:
        raise RuntimeError(f"encoder weights missing after manual load: {bad[:5]}")
    return model, {"loaded": "torch_load_weights_only", "missing_keys": len(missing), "unused_keys": len(unexpected)}


def encoder(model_name, size, train_ids, eval_sets, cases, seed, device, save_dir=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_OF.get(model_name, model_name))
    model, load_info = load_model(model_name)
    model = model.to(device)
    stats = collections.Counter(load_info)

    def encode(ids, read):
        ends, aps = zip(*(case_input(i, read) for i in ids))
        ends, aps = list(ends), [a or "-" for a in aps]
        enc = tok(ends, aps, truncation="only_first", max_length=MAXLEN, padding=False)
        full = tok(ends, aps, truncation=False, padding=False)
        stats["truncated"] += sum(len(f) > MAXLEN for f in full["input_ids"])
        stats["encoded"] += len(ids)
        return enc

    def batches(enc, ys, order):
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            feats = [{k: enc[k][j] for k in enc} for j in idx]
            b = tok.pad(feats, return_tensors="pt")
            b = {k: v.to(device) for k, v in b.items()}
            yield b, (torch.tensor([ys[j] for j in idx], device=device) if ys is not None else None)

    enc_tr = encode(train_ids, _read)
    y_tr = [cases[i]["y"] for i in train_ids]
    steps = EPOCHS * math.ceil(len(train_ids) / BATCH)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm", "LayerNorm.bias")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": WD},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=HP[size]["lr"])  # bias-corrected Adam (Mosbach 2021; Zhang 2021)
    warm = int(WARMUP * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    model.train()
    rng = random.Random(seed)
    losses = []
    for ep in range(EPOCHS):
        order = list(range(len(train_ids))); rng.shuffle(order)
        tot = 0.0
        for b, y in batches(enc_tr, y_tr, order):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(**b)
            loss = torch.nn.functional.cross_entropy(out.logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(y)
        losses.append(round(tot / len(train_ids), 4))
    model.eval()
    probs = {}
    with torch.no_grad():
        for name, (ids, read) in eval_sets.items():
            enc = encode(ids, read)
            ps = []
            for b, _ in batches(enc, None, list(range(len(ids)))):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    ps += torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().tolist()
            probs[name] = ps
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir, safe_serialization=True)
        tok.save_pretrained(save_dir)
    del model
    torch.cuda.empty_cache()
    return probs, {"train_loss_by_epoch": losses, **stats}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id, or 'tfidf_lr'")
    ap.add_argument("--size", choices=["base", "large"], default="base")
    ap.add_argument("--mode", required=True, choices=["cv4", "holdout", "temporal", "curve", "final"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fraction", type=float, default=1.0, help="curve mode: fraction of each training set")
    ap.add_argument("--robustness", action="store_true", help="holdout mode: also score B0's typo perturbations")
    ap.add_argument("--final", action="store_true", help="required for --mode final (test split)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE / "predictions")
    ap.add_argument("--only-task", help="run a single task (smoke tests), e.g. fold0")
    a = ap.parse_args()
    if a.mode == "final" and not a.final:
        sys.exit("The test split is predicted once, after every choice is frozen. Add --final.")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = load_cases()
    slug = a.model.split("/")[-1] + (f"_frac{a.fraction}" if a.mode == "curve" else "")
    out_dir = a.out_dir / a.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{slug}_seed{a.seed}.csv"
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    rows, meta = [], {"model": a.model, "mode": a.mode, "seed": a.seed, "device": device, "tasks": {}}
    t0 = time.time()
    for name, tr, ev in tasks(a.mode, cases, a.fraction, a.seed):
        if a.only_task and name != a.only_task:
            continue
        tr = dedup(tr, cases)
        eval_sets = {"clean": (ev, _read)}
        if a.robustness and a.mode == "holdout":
            sys.path.insert(0, str(ROOT / "systems/B0_rules"))
            from robustness import perturb, SEEDS, LEVELS
            for lv in LEVELS:
                for sd in SEEDS:
                    cache = {}

                    def pread(rid, kind, sd=sd, lv=lv, cache=cache):
                        if (rid, kind) not in cache:
                            cache[(rid, kind)] = perturb(_read(rid, kind), lv, random.Random(f"{sd}-{lv}-{rid}-{kind}"))
                        return cache[(rid, kind)]
                    eval_sets[f"typo{lv}_seed{sd}"] = (ev, pread)
        if a.model == "tfidf_lr":
            probs, info = {}, {}
            for k, (ids, rd) in eval_sets.items():
                probs[k], info, model = tfidf_lr(tr, ids, cases, rd, a.seed, device)
            if a.mode in SAVE_MODES:
                (MODELS / a.mode).mkdir(parents=True, exist_ok=True)
                torch.save(model, MODELS / a.mode / f"{slug}_seed{a.seed}.pt")
        else:
            save = (MODELS / a.mode / f"{slug}_seed{a.seed}") if a.mode in SAVE_MODES else None
            probs, info = encoder(a.model, a.size, tr, eval_sets, cases, a.seed, device, save)
        meta["tasks"][name] = {"n_train": len(tr), "n_eval": len(ev), **info}
        for k, ps in probs.items():
            for i, p in zip(ev, ps):
                rows.append({"record_id": i, "variant": k, "task": name, "prob_3y": f"{p:.6f}",
                             "prediction": "3y" if p >= 0.5 else "10y_or_screening"})
        print(f"[{name}] train {len(tr)} eval {len(ev)} {json.dumps(info)} elapsed {time.time() - t0:.0f}s", flush=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    meta["elapsed_s"] = round(time.time() - t0)
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
