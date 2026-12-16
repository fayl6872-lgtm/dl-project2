"""testb: fit a chosen LoRA placement on ALL 1,800 training rows, pick by validation, export test.

Recipe = the cross-validated one in cv_arch.py (carry-first worked targets built from train.csv
only, product-minus rows x3, 9 SFT epochs, then the 16-step GRPO recipe). Validation is used
only to score checkpoints; inference is columns.predict (one greedy completion per question).
"""
import argparse
import gc
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed

import cv_grpo
import train_columns as columns
import train_predict as p
import train_worked
from cv_arch import CONFIGS, LIMIT
from train_digit_sums import family_and_group
from train_holdout_continuation import prepared
from train_worked import supervised


def fit(config_name, seed, out, epochs):
    cfg = CONFIGS[config_name]
    out.mkdir(parents=True, exist_ok=False)
    cv_grpo.SEED = seed
    train_worked.SEED = seed
    set_seed(seed)
    base, tok = columns.configure()
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=cfg["r"], lora_alpha=2 * cfg["r"],
                                            target_modules=cfg["modules"], lora_dropout=0., bias="none"))
    params = [v for v in model.parameters() if v.requires_grad]
    count = sum(v.numel() for v in params)
    assert count <= LIMIT, count
    rows = p.records("train.csv")
    val = p.records("validation.csv")
    assert len(rows) == 1800 and len(val) == 300
    targets = {}
    prepared(rows, tok, "carry_first", targets_out=targets)
    multi = [r for r in rows if family_and_group(r["expression"])[0] == "product-minus"]
    p.dump(out / "sft-loss.json", supervised(model, tok, rows + multi + multi, targets, params, epochs))
    result = {"config": config_name, "seed": seed, "trainable": count, "scores": {}}
    result["scores"]["sft"] = p.evaluate(model, tok, val, out / "validation-sft.json")
    model.save_pretrained(out / "sft-adapter")
    set_seed(seed)
    scores, _ = cv_grpo.run_grpo(model, tok, params, rows, cv_grpo.VARIANTS["baseline"], val, out, "validation")
    result["scores"].update(scores)
    model.save_pretrained(out / "adapter")
    p.dump(out / "result.json", result)
    print(config_name, seed, result["scores"], flush=True)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--config", required=True, choices=list(CONFIGS))
    f.add_argument("--seeds", type=int, nargs="+", default=[2026])
    f.add_argument("--epochs", type=int, default=9)
    f.add_argument("--out", type=Path, default=Path("full"))
    e = sub.add_parser("predict")
    e.add_argument("--adapter", type=Path, required=True)
    e.add_argument("--csv", type=Path, required=True)
    args = cli.parse_args()
    p.EVAL_BATCH_SIZE = 48
    if args.cmd == "fit":
        for s in args.seeds:
            fit(args.config, s, args.out / f"{args.config}-s{s}", args.epochs)
    else:
        # Same 128-new-token cap as training/validation (columns.configure); the rules allow 128.
        # train_predict's module default is 64, which truncates long worked traces.
        p.LIMIT = 128
        columns.predict(str(args.adapter), args.csv)
