"""Prepare worked targets for A12 and CV, or reproduce the A9 and A10 continuations."""

import argparse
from collections import namedtuple
from pathlib import Path
import random

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import set_seed

import train_columns as columns
import train_predict as p
from train_digit_sums import PRODUCT, split, target
from train_worked import supervised


Example = namedtuple("Example", "ids prompt_length")


def prepared(rows, tok, style, targets_out=None):
    """A12 and CV consume the targets by ID. A9/A10 train on repeated adjacent rows."""
    samples = []
    for row in rows:
        text = target(row, style)
        if text is None:
            continue
        if targets_out is not None:
            targets_out[row["id"]] = text
            continue
        prefix = tok.encode(p.prompt(tok, row), add_special_tokens=False)
        suffix = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        assert len(suffix) <= 128
        example = Example(prefix + suffix, len(prefix))
        samples.extend([example] * (3 if PRODUCT.fullmatch(row["expression"]) else 1))
    return samples


def continuation_sft(model, tok, samples, params, epochs, lr, rng):
    """Project only states that predict completion tokens, as in the continuation runs."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    history = []
    for _ in range(epochs):
        model.train()
        rng.shuffle(samples)
        losses = []
        for i in range(0, len(samples), 12):
            batch = samples[i : i + 12]
            width = max(len(ex.ids) for ex in batch)
            ids = torch.tensor(
                [ex.ids + [tok.pad_token_id] * (width - len(ex.ids)) for ex in batch],
                device=model.device,
            )
            lengths = torch.tensor([len(ex.ids) for ex in batch], device=model.device)
            starts = torch.tensor([ex.prompt_length for ex in batch], device=model.device)
            pos = torch.arange(width, device=model.device)[None, :]
            mask = pos < lengths[:, None]
            score = (pos[:, 1:] >= starts[:, None]) & mask[:, 1:]
            base = model.get_base_model()
            states = base.model(
                input_ids=ids, attention_mask=mask.long(), use_cache=False
            ).last_hidden_state
            logits = base.lm_head(states[:, :-1][score]).float()
            loss = torch.nn.functional.cross_entropy(logits, ids[:, 1:][score])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(loss.item())
        history.append(sum(losses) / len(losses))
    return history


def fit_stage(style, rows, evaluation, out, source=None, added=None):
    # Seed, SFT epochs and LR, GRPO steps and LR, rollout temperature.
    seed, epochs, lr, steps, grpo_lr, temp = {
        "control": (171, 8, 1e-4, 8, 8e-6, 1.15),
        "compact": (222, 5, 6e-5, 8, 7e-6, 1.25),
        "carry_first": (271, 4, 5e-5, 12, 4e-6, 1.4),
        "refit": (491, 1, 1e-5, 8, 2e-6, 1.4),
    }[style]
    set_seed(seed)
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=False)
    base, tok = columns.configure()
    if source:
        model = PeftModel.from_pretrained(base, str(source), is_trainable=True)
    else:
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
    if added:
        rows = rows + added
    multi = [r for r in rows if PRODUCT.fullmatch(r["expression"])]
    if style in ("control", "compact"):
        targets = {}
        prepared(rows, tok, style, targets)
        loss = supervised(model, tok, rows + multi + multi, targets, params, epochs, learning_rate=lr)
    else:
        # A10 gives the newly included holdout rows one extra pass.
        samples = prepared(rows, tok, "carry_first")
        if added:
            samples += prepared(added, tok, "carry_first")
        loss = continuation_sft(model, tok, samples, params, epochs, lr, rng)
    p.dump(out / "sft-loss.json", loss)
    p.evaluate(model, tok, evaluation, out / "sft.json")
    opt = torch.optim.AdamW(params, lr=grpo_lr, weight_decay=0.01)
    p.TEMPERATURE = temp
    others = [r for r in rows if not PRODUCT.fullmatch(r["expression"])] if added else rows
    count = 3 if style == "control" else 4
    history = []
    best = -1
    for step in range(1, steps + 1):
        batch = rng.sample(multi, count) + rng.sample(others, 6 - count)
        history.append(p.grpo_step(model, tok, batch, opt, params, repetition_penalty=1.0))
        if step == steps or (style == "carry_first" and step == 4):
            score = p.evaluate(model, tok, evaluation, out / f"grpo-{step}.json")["all"]
            if score > best:
                best = score
                model.save_pretrained(out / "adapter")
            if best == 1:
                break
    p.dump(out / "grpo-history.json", history)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", choices=["A9", "A10"])
    args = cli.parse_args()
    fit, held = split(p.records("train.csv"))
    root = Path("runs")
    if args.run == "A9":
        fit_stage("control", fit, held, root / "control")
        fit_stage("compact", fit, held, root / "compact", root / "control/adapter")
        fit_stage("carry_first", fit, held, root / "A9", root / "compact/adapter")
    else:
        fit_stage("refit", fit, p.records("validation.csv"), root / "A10", root / "A9/adapter", held)
