"""testb experiment 1: grouped 5-fold cross-validation on the 1,800 TRAINING rows only.

Why: the official validation set is saturated (300/300), so it cannot tell two methods apart.
Here every fold trains a fresh rank-12 q/v LoRA adapter (811,008 trainable parameters) on 4/5 of
the training questions and is scored on the held-out 1/5. Commuted twins (e.g. 12 + 34 and
34 + 12) are kept in the same fold, so held-out questions are genuinely unseen.

Each fold: one supervised warm start (carry-first worked targets, the same train-only
construction used for testa_9/testa_10), then several GRPO variants, each restarted from the
same SFT weights with the same seed, so the only difference between variants is the GRPO recipe.
Validation and test rows are never read by this script.
"""

import argparse
import gc
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import set_seed

import train_columns as columns
import train_predict as p
from train_digit_sums import family_and_group
from train_holdout_continuation import prepared
from train_worked import supervised

SEED = 2026

# GRPO recipes compared on identical SFT starting points.
#   baseline: the recipe of testa_9/10 lineage (16 short updates, 4 samples per question).
#   long:     many more updates with 8 samples per question, so that rare mistakes on hard
#             questions actually show up inside groups and produce a learning signal.
VARIANTS = {
    "baseline": dict(steps=16, group=4, temperature=1.4, lr=4e-6, evals=(16,)),
    "long": dict(steps=48, group=8, temperature=1.2, lr=4e-6, evals=(48,)),
}


def make_folds(rows, k=5):
    keys = defaultdict(list)
    for r in rows:
        keys[family_and_group(r["expression"])[0]].append(family_and_group(r["expression"]))
    rng = random.Random(SEED)
    assign = {}
    for family in sorted(keys):
        unique = sorted(set(keys[family]))
        rng.shuffle(unique)
        for i, key in enumerate(unique):
            assign[key] = i % k
    return [[r for r in rows if assign[family_and_group(r["expression"])] == f] for f in range(k)]


def family_schedule(step):
    # Same mix as the run34 pilots: 3 product-minus, 1 difference-product, 2 alternating others.
    return ["product-minus"] * 3 + [
        "difference-product",
        ("plus", "minus")[step % 2],
        ("times", "sum-product")[step % 2],
    ]


def run_grpo(model, tok, params, rows, cfg, held, out, name):
    by_family = defaultdict(list)
    for r in rows:
        by_family[family_and_group(r["expression"])[0]].append(r)
    p.GROUP = cfg["group"]
    p.TEMPERATURE = cfg["temperature"]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
    rng = random.Random(SEED)
    history, scores = [], {}
    tic = time.monotonic()
    for step in range(1, cfg["steps"] + 1):
        batch, used = [], set()
        for family in family_schedule(step):
            row = rng.choice([r for r in by_family[family] if r["id"] not in used])
            used.add(row["id"])
            batch.append(row)
        history.append(p.grpo_step(model, tok, batch, opt, params, repetition_penalty=1.0))
        if step in cfg["evals"]:
            key = f"{name}-{step}"
            scores[key] = p.evaluate(model, tok, held, out / f"{key}.json")
    p.dump(out / f"{name}-history.json", history)
    p.GROUP = 4
    return scores, time.monotonic() - tic


def run_fold(index, fit, held, out, epochs):
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    base, tok = columns.configure()
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=12,
            lora_alpha=24,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
            bias="none",
        ),
    )
    params = [v for v in model.parameters() if v.requires_grad]
    assert sum(v.numel() for v in params) == 811008
    targets = {}
    prepared(fit, tok, "carry_first", targets_out=targets)
    multi = [r for r in fit if family_and_group(r["expression"])[0] == "product-minus"]
    tic = time.monotonic()
    loss = supervised(model, tok, fit + multi + multi, targets, params, epochs)
    sft_seconds = time.monotonic() - tic
    p.dump(out / "sft-loss.json", loss)
    result = {
        "fold": index,
        "fit": len(fit),
        "held": len(held),
        "targets": len(targets),
        "sft_seconds": sft_seconds,
        "scores": {},
    }
    result["scores"]["sft"] = p.evaluate(model, tok, held, out / "sft.json")
    sft_state = {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}
    for name, cfg in VARIANTS.items():
        set_peft_model_state_dict(model, sft_state)
        set_seed(SEED)
        scores, seconds = run_grpo(model, tok, params, fit, cfg, held, out, name)
        result["scores"].update(scores)
        result[f"{name}_seconds"] = seconds
        p.dump(out / "result.json", result)
    result["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    p.dump(out / "result.json", result)
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("runs/cv_grpo"))
    cli.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3])
    cli.add_argument("--epochs", type=int, default=9)
    args = cli.parse_args()
    p.EVAL_BATCH_SIZE = 48
    rows = p.records("train.csv")
    assert len(rows) == 1800 and all(r["id"].startswith("train_") for r in rows)
    folds = make_folds(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    p.dump(args.out / "folds.json", [[r["id"] for r in f] for f in folds])
    for i in args.folds:
        held = folds[i]
        fit = [r for j, f in enumerate(folds) if j != i for r in f]
        print(f"fold {i}: fit {len(fit)} held {len(held)}", flush=True)
        run_fold(i, fit, held, args.out / f"fold{i}", args.epochs)
