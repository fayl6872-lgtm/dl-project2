"""testb experiment 3: which LoRA placement works best? Grouped 5-fold CV on TRAINING rows only.

Same folds, seed, carry-first SFT targets and 16-step GRPO recipe as cv_grpo.py (the testa_9/10
recipe). The only thing that changes between configs is where the LoRA adapters go and their rank.
Every config stays under the 1,000,000 trainable-parameter limit. Validation and test rows are
never read here.

Qwen2.5-0.5B per layer: q/o 896->896, k/v 896->128, gate/up 896->4864, down 4864->896.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed

import train_columns as columns
import train_predict as p
from cv_grpo import SEED, VARIANTS, make_folds, run_grpo
from train_digit_sums import family_and_group
from train_holdout_continuation import prepared
from train_worked import supervised

LIMIT = 1_000_000
CONFIGS = {
    "qv12": dict(r=12, modules=["q_proj", "v_proj"]),  # 811,008 (testa_10)
    "qkvo7": dict(r=7, modules=["q_proj", "k_proj", "v_proj", "o_proj"]),  # 946,176
    "qvo9": dict(r=9, modules=["q_proj", "v_proj", "o_proj"]),  # 995,328
    "mlp2": dict(r=2, modules=["gate_proj", "up_proj", "down_proj"]),  # 829,440
}


def wrong_ids(path, held):
    answers = {r["id"]: int(r["answer"]) for r in held}
    rows = json.loads(Path(path).read_text())
    return [r["id"] for r in rows if r.get("prediction") != answers[r["id"]]]


def run(config_name, index, fit, held, out, epochs):
    cfg = CONFIGS[config_name]
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    base, tok = columns.configure()
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg["r"],
            lora_alpha=2 * cfg["r"],
            target_modules=cfg["modules"],
            lora_dropout=0.0,
            bias="none",
        ),
    )
    params = [v for v in model.parameters() if v.requires_grad]
    count = sum(v.numel() for v in params)
    assert count <= LIMIT, count
    targets = {}
    prepared(fit, tok, "carry_first", targets_out=targets)
    multi = [r for r in fit if family_and_group(r["expression"])[0] == "product-minus"]
    tic = time.monotonic()
    p.dump(out / "sft-loss.json", supervised(model, tok, fit + multi + multi, targets, params, epochs))
    result = {
        "config": config_name,
        "fold": index,
        "trainable": count,
        "held": len(held),
        "sft_seconds": time.monotonic() - tic,
        "scores": {},
    }
    result["scores"]["sft"] = p.evaluate(model, tok, held, out / "sft.json")
    result["wrong_after_sft"] = wrong_ids(out / "sft.json", held)
    p.dump(out / "result.json", result)
    set_seed(SEED)
    scores, seconds = run_grpo(model, tok, params, fit, VARIANTS["baseline"], held, out, "baseline")
    result["scores"].update(scores)
    result["grpo_seconds"] = seconds
    result["wrong_after_grpo"] = wrong_ids(out / "baseline-16.json", held)
    result["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    p.dump(out / "result.json", result)
    print(config_name, index, result["scores"], flush=True)
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("runs/cv_arch"))
    cli.add_argument("--configs", nargs="*", default=list(CONFIGS))
    cli.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    cli.add_argument("--epochs", type=int, default=9)
    args = cli.parse_args()
    p.EVAL_BATCH_SIZE = 48
    rows = p.records("train.csv")
    assert len(rows) == 1800 and all(r["id"].startswith("train_") for r in rows)
    folds = make_folds(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for i in args.folds:
        held = folds[i]
        fit = [r for j, f in enumerate(folds) if j != i for r in f]
        for name in args.configs:
            if (args.out / name / f"fold{i}" / "result.json").exists() and "baseline-16" in json.loads(
                (args.out / name / f"fold{i}" / "result.json").read_text()
            )["scores"]:
                continue
            run(name, i, fit, held, args.out / name / f"fold{i}", args.epochs)
