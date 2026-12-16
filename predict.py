"""Single greedy generation for the course splits or a fresh CSV with id,expression."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from reward import INVALID, messages, parse_answer

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT_A = (
    "Calculate {expression} using standard order of operations. Show brief working. "
    "End with a separate line FINAL: followed by the integer answer."
)


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"id", "expression"} <= rows[0].keys():
        raise ValueError("Expected a nonempty CSV with id and expression")
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate question IDs")
    return rows


def load_base(pipeline, sft=False, bf16=False):
    device = (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype = torch.float32
    if bf16:
        dtype = torch.bfloat16
    elif device == "cuda":
        if torch.cuda.get_device_capability()[0] >= 8:
            dtype = torch.bfloat16
        elif not sft:
            dtype = torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    if pipeline == "A":
        model.generation_config.repetition_penalty = 1.0
    return model, tok


def prompt(tok, expression, pipeline):
    chat = (
        [{"role": "user", "content": PROMPT_A.format(expression=expression)}]
        if pipeline == "A"
        else messages(expression)
    )
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def inputs_for(model, tok, rows, pipeline):
    prompts = [prompt(tok, row["expression"], pipeline) for row in rows]
    return tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)


@torch.inference_mode()
def evaluate(model, tok, rows, path, pipeline, batch_size, limit=128):
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = []
    with path.with_suffix(".jsonl").open("w", encoding="utf8") as traces:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            inputs = inputs_for(model, tok, batch, pipeline)
            ids = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=limit,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            texts = tok.batch_decode(ids[:, inputs.input_ids.size(1) :], skip_special_tokens=True)
            for row, text in zip(batch, texts, strict=True):
                answer = parse_answer(text)
                predictions.append((row["id"], answer))
                traces.write(json.dumps(dict(id=row["id"], completion=text, prediction=answer)) + "\n")
            print(f"{len(predictions)}/{len(rows)}", flush=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        writer.writerows(predictions)
    print(f"{path} | invalid: {sum(y == INVALID for _, y in predictions)}")
    if "answer" in rows[0]:
        correct = [int(r["answer"]) == pred for r, (_, pred) in zip(rows, predictions, strict=True)]
        for level in ("overall", "easy", "medium", "hard"):
            hits = [
                ok for r, ok in zip(rows, correct) if level == "overall" or r.get("difficulty") == level
            ]
            if hits:
                print(f"{level:7} {sum(hits)}/{len(hits)} ({sum(hits)/len(hits):.2%})")
        return sum(correct)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", help="A12, A12-sft, A9, B8b, B0 (frozen), B1, or another training run")
    p.add_argument("--data", type=Path, default=Path("data/validation.csv"))
    p.add_argument("--adapter", type=Path, help="Override the saved adapter path")
    p.add_argument("--out", type=Path, help="Output CSV (a trace JSONL is written alongside)")
    p.add_argument("--batch", type=int)
    p.add_argument("--bf16", action="store_true", help="Use the original A12 precision even on CPU")
    args = p.parse_args()
    pipeline = args.run[0]
    if args.batch is not None and args.batch <= 0:
        p.error("--batch must be positive")
    if pipeline not in ("A", "B") or (args.run == "B0" and args.adapter):
        p.error("Use an A/B run ID. B0 takes no adapter.")
    rows = read_rows(args.data)
    out = args.out or Path("predictions") / args.run / f"{args.data.stem}.csv"
    if out.suffix != ".csv" or out.resolve() == args.data.resolve():
        p.error("Choose an output CSV distinct from the input")
    count = 0
    if args.run != "B0":
        shipped = ROOT / "adapters" / args.run
        adapter = args.adapter or (shipped if shipped.exists() else Path("runs") / args.run / "adapter")
        if not (adapter / "adapter_config.json").is_file():
            p.error(f"Missing adapter in {adapter}. Train first or set --adapter.")
    model, tok = load_base(pipeline, bf16=args.bf16)
    if args.run != "B0":
        model = PeftModel.from_pretrained(model, str(adapter))
        count = sum(v.numel() for k, v in model.named_parameters() if "lora_" in k)
        assert 0 < count <= 1_000_000
    print(f"{args.run} | {model.device} {model.dtype} | trainable parameters during fitting: {count:,}")
    short = args.run in ("B0", "B1")
    batch = (
        48 if pipeline == "A" else 16 if short else 32 if args.run in {"B4", "B5a", "B5b", "B6"} else 64
    )
    evaluate(model, tok, rows, out, pipeline, args.batch or batch, 64 if short else 128)


if __name__ == "__main__":
    main()
