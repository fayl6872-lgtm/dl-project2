"""Reproduce A1 from the frozen model, or re-score its archived validation outputs."""

import argparse
import gzip
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import set_seed

import train_predict as p
from predict import REVISION
from train_worked import supervised

STAGES = (("Frozen", "A1-base"), ("SFT", "A1-sft"), ("GRPO (80 steps)", "A1"))
GRPO_EVALUATIONS = (40, 80)


def replay():
    with gzip.open(p.ROOT / "results" / "outputs.json.gz", "rt", encoding="utf-8") as f:
        outputs = json.load(f)
    for stage, key in STAGES:
        predictions = [p.parse_answer(t) for t in outputs[key]]
        correct = sum(
            predicted == gold
            for predicted, (_, _, gold) in zip(predictions, outputs["labels"], strict=True)
        )
        print(f"{stage:16} {correct}/{len(predictions)}  (invalid: {predictions.count(p.INVALID)})")


def fit_sft(train, validation, out):
    set_seed(p.SEED)
    model, tok = p.load_base()
    # A1 used the base model's original penalty for greedy evaluation.
    model.generation_config.repetition_penalty = 1.1
    scores = {"base": p.evaluate(model, tok, validation, out / "base-validation.json")}
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0, bias="none", revision=REVISION,
        ),
    )
    params = [param for param in model.parameters() if param.requires_grad]
    assert sum(param.numel() for param in params) == 540_672
    targets = {
        row["id"]: f"{row['expression']} = {row['answer']}\nFINAL: {row['answer']}"
        for row in train
    }
    p.dump(out / "sft-loss.json", supervised(model, tok, train, targets, params, epochs=2))
    scores["sft"] = p.evaluate(model, tok, validation, out / "sft-validation.json")
    model.save_pretrained(out / "sft-adapter")
    p.dump(out / "validation.json", scores)
    return scores


def fit_grpo(train, validation, out, scores):
    # The original run reloaded the SFT adapter and reset the seed before GRPO.
    set_seed(p.SEED)
    model, tok = p.load_base()
    model.generation_config.repetition_penalty = 1.1
    model = PeftModel.from_pretrained(model, str(out / "sft-adapter"), is_trainable=True)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.01)
    pools = [
        [r for r in train if r["difficulty"] == difficulty]
        for difficulty in ("easy", "medium", "hard")
    ]
    rng = random.Random(p.SEED)
    history = []
    best = -1.0
    steps = GRPO_EVALUATIONS[-1]
    for step in range(1, steps + 1):
        batch = [row for n, pool in enumerate(pools, start=1) for row in rng.sample(pool, n)]
        stats = p.grpo_step(model, tok, batch, optimizer, params, repetition_penalty=1.0)
        history.append(dict(step=step, **stats))
        if step % 10 == 0:
            print(f"GRPO {step}/{steps}", flush=True)
        if step in GRPO_EVALUATIONS:
            name = f"grpo-{step}"
            scores[name] = p.evaluate(model, tok, validation, out / f"{name}-validation.json")
            if scores[name]["all"] > best:
                best = scores[name]["all"]
                model.save_pretrained(out / "adapter")
            p.dump(out / "grpo-history.json", history)
            p.dump(out / "validation.json", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/A1"), help="New run directory")
    parser.add_argument("--replay", action="store_true", help="Re-score saved text without loading Qwen")
    args = parser.parse_args()
    if args.replay:
        replay()
        return
    p.LIMIT = 64
    p.EVAL_BATCH_SIZE = 12
    p.GROUP = 4
    p.TEMPERATURE = 0.9
    train = p.records("train.csv")
    validation = p.records("validation.csv")
    assert len(train) == 1800 and all(r["id"].startswith("train_") for r in train)
    assert len(validation) == 300 and all(r["id"].startswith("validation_") for r in validation)
    args.out.mkdir(parents=True, exist_ok=False)
    scores = fit_sft(train, validation, args.out)
    fit_grpo(train, validation, args.out, scores)


if __name__ == "__main__":
    main()
