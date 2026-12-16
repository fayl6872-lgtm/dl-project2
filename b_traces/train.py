"""Train a reported B run using cached samples or fresh draws from b_traces.sample."""

import argparse
from dataclasses import asdict, dataclass
import gzip
import json
import math
from pathlib import Path
import random

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import get_cosine_schedule_with_warmup, set_seed

from predict import REVISION, load_base, prompt, read_rows
from reward import arithmetic_reward, messages
from .traces import demonstrations, load_samples, questions


@dataclass(frozen=True)
class Schedule:
    parent: str | None
    steps: int
    group: int
    batch: int
    accumulation: int
    temperature: float
    lr: float
    beta: float
    tokens: int


# Batch counts completions. B8b uses (32 x 2) / 8 = 8 prompts per optimizer step.
GRPO = {
    "B1": Schedule(None, 150, 4, 2, 4, 0.9, 2e-5, 0.02, 64),
    "B5a": Schedule("B4", 200, 8, 8, 2, 0.9, 2e-5, 0.0, 96),
    "B5b": Schedule("B4", 200, 8, 8, 2, 0.9, 2e-5, 0.0, 96),
    "B8a": Schedule("B7", 200, 8, 8, 2, 1.2, 5e-5, 0.0, 128),
    "B8b": Schedule("B7", 100, 8, 32, 2, 1.2, 5e-5, 0.0, 128),
}
SFT = {
    "B4": "B4",
    "B6": "B6",
    "B7": "B7",
    "B9": "B9",
    "B9b": "B9b",
    "B13a": "B13a",
    "B11": "B7",
    "B11b": "B7",
}


def supervised(model, tok, rows, lr, epochs=2, batch=16):
    data = []
    for row in rows:
        x = tok.encode(prompt(tok, row["expression"], "B"), add_special_tokens=False)
        y = tok.encode(row["completion"].strip(), add_special_tokens=False) + [tok.eos_token_id]
        data.append((x + y, [-100] * len(x) + y))
    params = [v for v in model.parameters() if v.requires_grad]
    total = math.ceil(len(data) / batch) * epochs
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    history = []
    model.train()
    for _ in range(epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for i in range(0, len(order), batch):
            items = [data[j] for j in order[i : i + batch]]
            width = max(len(x) for x, _ in items)
            ids = torch.tensor(
                [x + [tok.pad_token_id] * (width - len(x)) for x, _ in items], device=model.device
            )
            labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in items], device=model.device)
            mask = torch.tensor(
                [[1] * len(x) + [0] * (width - len(x)) for x, _ in items], device=model.device
            )
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step = len(history) + 1
            history.append(dict(step=step, loss=loss.item(), lr=sched.get_last_lr()[0]))
            if step % 10 == 0 or step == total:
                print(f"SFT {step}/{total}: {loss.item():.4f}", flush=True)
            if model.device.type == "mps" and step % 5 == 0:
                torch.mps.empty_cache()
    return history


def reinforce(model, tok, rows, cfg, out, seed):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    ds = Dataset.from_list(
        [dict(prompt=messages(r["expression"]), answer=int(r["answer"])) for r in rows]
    )
    args = GRPOConfig(
        output_dir=str(out),
        max_steps=cfg.steps,
        per_device_train_batch_size=cfg.batch,
        gradient_accumulation_steps=cfg.accumulation,
        num_generations=cfg.group,
        max_prompt_length=128,
        max_completion_length=cfg.tokens,
        learning_rate=cfg.lr,
        temperature=cfg.temperature,
        top_p=1.0,
        top_k=None,
        beta=cfg.beta,
        loss_type="grpo",
        num_iterations=1,
        fp16=model.dtype == torch.float16,
        bf16=model.dtype == torch.bfloat16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=seed,
    )
    trainer = GRPOTrainer(
        model=model, args=args, processing_class=tok, reward_funcs=arithmetic_reward, train_dataset=ds
    )
    trainer.train()
    return trainer.state.log_history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", choices=sorted(SFT.keys() | GRPO.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fresh", action="store_true", help="Read regenerated samples from runs/samples")
    p.add_argument("--out", type=Path, help="New run directory")
    a = p.parse_args()
    out = a.out or Path("runs") / (a.run if a.seed == 42 else f"{a.run}-s{a.seed}")
    cfg = GRPO.get(a.run)
    rank = 12 if a.run in ("B11", "B11b") else 8
    lr = 1e-4 if a.run == "B11b" else 2e-4
    rows = read_rows("data/train.csv")
    if not all(r["id"].startswith("train_") for r in rows):
        raise ValueError("Expected only the course training split")
    if a.fresh:
        cache = {}
        for path in Path("runs/samples").glob("*.json.gz"):
            with gzip.open(path, "rt") as f:
                cache[path.name.split(".")[0]] = json.load(f)
    else:
        cache = load_samples()
    try:
        data = questions(rows, a.run, cache) if cfg else demonstrations(rows, cache, SFT[a.run])
    except KeyError as error:
        p.error(f"Missing sample key {error}. Check the CSV and generated samples.")
    if cfg and cfg.parent:
        source = Path("runs") / cfg.parent / "adapter"
        if not (source / "adapter_config.json").exists():
            p.error(f"First run python -m b_traces.train {cfg.parent}")
    if out.exists():
        p.error(f"{out} already exists. Choose an unused output location.")
    set_seed(a.seed)
    base, tok = load_base("B", sft=not cfg)
    if cfg and cfg.parent:
        model = PeftModel.from_pretrained(base, str(source), is_trainable=True)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=rank,
                lora_alpha=2 * rank,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0,
                bias="none",
            ),
        )
    model.peft_config["default"].revision = REVISION
    for v in model.parameters():
        if v.requires_grad:
            v.data = v.data.float()
    count = sum(v.numel() for v in model.parameters() if v.requires_grad)
    assert count == rank * 67584 <= 1_000_000
    print(f"{a.run}: {count:,} trainable parameters | {len(data)} examples", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    schedule = asdict(cfg) if cfg else dict(epochs=2, batch=16, lr=lr)
    config = dict(run=a.run, seed=a.seed, rank=rank, examples=len(data), fresh=a.fresh, **schedule)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    history = reinforce(model, tok, data, cfg, out, a.seed) if cfg else supervised(model, tok, data, lr)
    model.save_pretrained(out / "adapter")
    (out / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
