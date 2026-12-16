"""Shared model, validation, original submission export and on-policy GRPO."""

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reward import parse_answer, arithmetic_reward, INVALID
from predict import load_base as load_qwen, PROMPT_A as PROMPT

DATA = ROOT / "data"
SEED = 42
GROUP = 4
TEMPERATURE = 1.4
LIMIT = 128
EVAL_BATCH_SIZE = 48
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def dump(path, content):
    path.write_text(json.dumps(content, indent=2), encoding="utf8")


def records(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_base():
    return load_qwen("A")


def prompt(tok, row):
    messages = [{"role": "user", "content": PROMPT.format(expression=row["expression"])}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_batch(tok, rows):
    return tok(
        [prompt(tok, row) for row in rows], add_special_tokens=False, padding=True, return_tensors="pt"
    ).to(DEVICE)


@torch.inference_mode()
def evaluate(model, tok, rows, outfile):
    model.eval()
    results = []
    for start in range(0, len(rows), EVAL_BATCH_SIZE):
        batch = rows[start : start + EVAL_BATCH_SIZE]
        inputs = prompt_batch(tok, batch)
        generated = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=LIMIT,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        for row, text in zip(
            batch, tok.batch_decode(generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        ):
            results.append(dict(id=row["id"], completion=text, prediction=parse_answer(text)))
    dump(outfile, results)
    if "answer" not in rows[0]:
        return results
    summary = {}
    for level in ("all", "easy", "medium", "hard"):
        subset = [(r, p) for r, p in zip(rows, results) if level == "all" or r["difficulty"] == level]
        summary[level] = sum(int(r["answer"]) == p["prediction"] for r, p in subset) / len(subset)
    summary["invalid"] = sum(p["prediction"] == INVALID for p in results)
    print(outfile.stem, summary, flush=True)
    return summary


def log_probs(model, seq, attention, n):
    # Match left-padding positions used in generation. Score only continuation tokens.
    positions = (attention.cumsum(1) - 1).masked_fill(attention == 0, 1)
    # testb: Transformers 5.x renamed num_logits_to_keep -> logits_to_keep and silently ignores the
    # old name. Request the last n+1 positions and slice explicitly so both versions agree.
    logits = (
        model(
            input_ids=seq,
            attention_mask=attention,
            position_ids=positions,
            logits_to_keep=n + 1,
            use_cache=False,
        )
        .logits[:, -(n + 1) :][:, :-1]
        .contiguous()
        .float()
    )
    logits = logits / TEMPERATURE
    targets = seq[:, -n:]
    return -F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)


def grpo_step(model, tok, batch, opt, params, repetition_penalty=1.1):
    model.eval()  # No dropout; gradients are enabled in the update below.
    seeds = prompt_batch(tok, batch)
    with torch.no_grad():
        seq = model.generate(
            **seeds,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=1.0,
            top_k=0,
            num_return_sequences=GROUP,
            max_new_tokens=LIMIT,
            pad_token_id=tok.pad_token_id,
            repetition_penalty=repetition_penalty,
        )
        tail = seq[:, seeds.input_ids.shape[1] :]
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos
        stops = torch.isin(tail, torch.tensor(eos, device=seq.device))
        valid = stops.int().cumsum(1) - stops.int() == 0
        attention = torch.cat(
            (seeds.attention_mask.repeat_interleave(GROUP, dim=0), valid.long()), dim=1
        )
        texts = tok.batch_decode(tail, skip_special_tokens=True)
        rewards = arithmetic_reward(texts, [row["answer"] for row in batch for _ in range(GROUP)])
        reward = torch.tensor(rewards, device=seq.device).view(-1, GROUP)
        std = reward.std(1, keepdim=True)
        adv = ((reward - reward.mean(1, keepdim=True)) / (std + 1e-4)).flatten()
    # Single on-policy update. Detached current log probabilities are the rollout policy.
    # No KL penalty. Each sampled sequence has equal weight regardless of length.
    opt.zero_grad(set_to_none=True)
    for i in range(0, len(seq), 4):
        idx = slice(i, i + 4)
        logp = log_probs(model, seq[idx], attention[idx], tail.shape[1])
        ratio = (logp - logp.detach()).exp()
        advantage = adv[idx, None]
        gain = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        loss = -((gain * valid[idx]).sum(1) / valid[idx].sum(1)).sum() / len(seq)
        loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    return {
        "mean_reward": reward.mean().item(),
        "mixed_groups": int((std > 0).sum()),
        "correct": sum(r == 1.0 for r in rewards),
        "sampled": len(rewards),
    }


def predict(adapter, out):
    set_seed(SEED)
    model, tok = load_base()
    model = PeftModel.from_pretrained(model, adapter)
    count = sum(v.numel() for name, v in model.named_parameters() if "lora_" in name)
    assert 0 < count <= 1_000_000
    print(f"Trainable parameters during fitting: {count:,}", flush=True)
    rows = records("test.csv")
    template = records("sample_submission.csv")
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == 600 and ids == [r["id"] for r in template]
    traces = evaluate(model, tok, rows, out.with_suffix(".json"))
    with out.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        writer.writerows((r["id"], r["prediction"]) for r in traces)
    with out.open(newline="", encoding="utf8") as f:
        reader = csv.DictReader(f)
        saved = list(reader)
        assert reader.fieldnames == ["id", "answer"] and len(saved) == 600
        assert all(
            row["id"] == trace["id"] and int(row["answer"]) == parse_answer(trace["completion"])
            for row, trace in zip(saved, traces)
        )
    print(
        "Verified 600 predictions. Invalid completions:", sum(t["prediction"] == INVALID for t in traces)
    )
