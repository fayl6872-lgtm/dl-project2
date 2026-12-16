"""Optional resampling from the frozen model or B7. This file is never used at inference."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import set_seed

from predict import load_base, prompt, read_rows
from reward import parse_answer
from .traces import PRODUCT

SYSTEM = (
    "You are a careful calculator. Answer with plain text only, no LaTeX, no explanations. "
    'Write each single operation on its own line as "a op b = c", following the order of '
    'operations, then a last line "FINAL: <integer>".'
)
# Hand-written format demonstrations (not from train/val/test); they only show the layout.
SHOTS = [
    ("(12 + 7) * 3", "12 + 7 = 19\n19 * 3 = 57\nFINAL: 57"),
    ("8 + 6 * 4", "6 * 4 = 24\n8 + 24 = 32\nFINAL: 32"),
]


DECOMP_SYSTEM = (
    "You are a careful calculator. Answer with plain text only, no LaTeX, no explanations. "
    'Follow the order of operations and write one step per line as "a op b = c". '
    "When BOTH factors of a multiplication have two digits, split the second factor into tens "
    'and ones: write "a * b = a * tens + a * ones", then each partial product on its own line, '
    'then their sum. End with a last line "FINAL: <integer>".'
)
# Hand-written layout demonstrations; none of these expressions appear in train/val/test.
DECOMP_SHOTS = [
    (
        "27 * 35 - 48",
        "27 * 35 = 27 * 30 + 27 * 5\n27 * 30 = 810\n27 * 5 = 135\n810 + 135 = 945\n945 - 48 = 897\nFINAL: 897",
    ),
    ("(41 - 17) * 6", "41 - 17 = 24\n24 * 6 = 144\nFINAL: 144"),
    (
        "63 * 58 - 91",
        "63 * 58 = 63 * 50 + 63 * 8\n63 * 50 = 3150\n63 * 8 = 504\n3150 + 504 = 3654\n3654 - 91 = 3563\nFINAL: 3563",
    ),
    ("52 + 38", "52 + 38 = 90\nFINAL: 90"),
]


DECOMP2_SYSTEM = (
    "You are a careful calculator. Answer with plain text only, no LaTeX, no explanations. "
    'Follow the order of operations and write one step per line as "a op b = c". '
    "When BOTH factors of a multiplication have two digits, split the second factor into tens and "
    'ones: write "a * b = a * tens + a * ones". For "a * tens", first multiply a by the tens digit, '
    'then append a zero. Then add the partial products. End with a last line "FINAL: <integer>".'
)
# Hand-written layout demonstrations; none of these expressions appear in train/val/test.
DECOMP2_SHOTS = [
    (
        "27 * 35 - 48",
        "27 * 35 = 27 * 30 + 27 * 5\n27 * 3 = 81\n27 * 30 = 810\n27 * 5 = 135\n810 + 135 = 945\n945 - 48 = 897\nFINAL: 897",
    ),
    ("(41 - 17) * 6", "41 - 17 = 24\n24 * 6 = 144\nFINAL: 144"),
    (
        "63 * 58 - 91",
        "63 * 58 = 63 * 50 + 63 * 8\n63 * 5 = 315\n63 * 50 = 3150\n63 * 8 = 504\n3150 + 504 = 3654\n3654 - 91 = 3563\nFINAL: 3563",
    ),
    ("52 + 38", "52 + 38 = 90\nFINAL: 90"),
]


STYLES = {
    "B4": (SYSTEM, SHOTS),
    "B6": (DECOMP_SYSTEM, DECOMP_SHOTS),
    "B7": (DECOMP2_SYSTEM, DECOMP2_SHOTS),
}


def format_prompt(tok, expr, run):
    if run not in STYLES:
        return prompt(tok, expr, "B"), ""
    system, shots = STYLES[run]
    msgs = [{"role": "system", "content": system}]
    for q, ans in shots:
        msgs += [{"role": "user", "content": f"Calculate {q}."}, {"role": "assistant", "content": ans}]
    msgs.append({"role": "user", "content": f"Calculate {expr}."})
    prefix = ""
    if run in ("B6", "B7"):
        a, b = PRODUCT.fullmatch(expr).groups()
        prefix = f"{a} * {b} = {a} * "
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix, prefix


@torch.inference_mode()
def sample(run, rows, adapter):
    set_seed(0)
    model, tok = load_base("B")
    if run not in STYLES:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    if run in ("B6", "B7"):
        rows = [r for r in rows if PRODUCT.fullmatch(r["expression"])]
    if run == "B8b":
        rows = [r for r in rows if r["difficulty"] == "hard"]
    batch, k, temp = {
        "B4": (16, 4, 0.7),
        "B6": (2, 8, 0.7),
        "B7": (2, 8, 0.7),
        "B8b": (16, 8, 1.2),
        "B9": (32, 4, 0.8),
    }[run]
    options = dict(
        max_new_tokens=128,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
        do_sample=True,
        temperature=temp,
        top_p=1.0,
        top_k=0,
        num_return_sequences=k,
    )
    if run not in STYLES:
        options["repetition_penalty"] = 1.0
    result = {}
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        prompts, prefixes = zip(*(format_prompt(tok, r["expression"], run) for r in chunk))
        x = tok(list(prompts), padding=True, add_special_tokens=False, return_tensors="pt").to(
            model.device
        )
        ids = model.generate(**x, **options)
        texts = tok.batch_decode(ids[:, x.input_ids.shape[1] :], skip_special_tokens=True)
        for j, r in enumerate(chunk):
            samples = [prefixes[j] + t for t in texts[j * k : (j + 1) * k]]
            if run == "B8b":
                result[r["id"]] = sum(parse_answer(t) == int(r["answer"]) for t in samples)
            else:
                result[r["id"]] = list(dict.fromkeys(samples))
        print(run, len(result), "/", len(rows), flush=True)
        if model.device.type == "mps":
            torch.mps.empty_cache()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=["B4", "B6", "B7", "B8b", "B9"])
    parser.add_argument("--adapter", type=Path, default=Path("runs/B7/adapter"))
    args = parser.parse_args()
    result = sample(args.run, read_rows("data/train.csv"), args.adapter)
    out = Path("runs/samples") / f"{args.run}.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        json.dump(result, f)
