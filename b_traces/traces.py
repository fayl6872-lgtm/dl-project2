"""Construct the SFT and GRPO training subsets from sampled Qwen completions."""

import gzip
import json
from pathlib import Path
import re

from reward import parse_answer

PRODUCT = re.compile(r"(\d\d) \* (\d\d) - \d+")
STEP = re.compile(r"-?\d+ [-+*] -?\d+ = -?\d+")
SPLIT = re.compile(r"\d+ \* \d+ = \d+ \* \d+ \+ \d+ \* \d+")
IDENTITY = re.compile(r"(\d+ \* \d+) = \1")


def load_samples(path=Path(__file__).with_name("samples.json.gz")):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def clean(text, repair):
    lines = text.strip().splitlines()
    if repair:
        lines = [line for line in lines if not IDENTITY.fullmatch(line.strip())]
    nonempty = [line.strip() for line in lines if line.strip()]
    if not nonempty or not re.fullmatch(r"FINAL: -?\d+", nonempty[-1]):
        return None
    if all(STEP.fullmatch(line) or SPLIT.fullmatch(line) for line in nonempty[:-1]):
        return "\n".join(lines).strip()


def accepted(rows, samples, repair=False):
    """Keep up to two different solutions in original sample order per question."""
    result = []
    for row in rows:
        if not row["id"].startswith("train_"):
            raise ValueError("Expected a training ID")
        seen = set()
        for text in samples[row["id"]]:
            if parse_answer(text) != int(row["answer"]):
                continue
            text = clean(text, repair)
            if text and text not in seen:
                result.append(dict(row, completion=text))
                seen.add(text)
            if len(seen) == 2:
                break
    return result


def demonstrations(rows, cache, run):
    if run in ("B9", "B9b", "B13a"):
        data = accepted(rows, cache["B9"], repair=run == "B13a")
        if run == "B9b":
            covered = {r["id"] for r in data}
            data.extend(r for r in demonstrations(rows, cache, "B7") if r["id"] not in covered)
        return data
    if run == "B4":
        return accepted(rows, cache["B4"])
    if run not in ("B6", "B7"):
        raise ValueError(run)
    other = [r for r in rows if not PRODUCT.fullmatch(r["expression"])]
    products = [r for r in rows if PRODUCT.fullmatch(r["expression"])]
    return accepted(other, cache["B4"]) + accepted(products, cache[run])


def questions(rows, run, cache):
    if run in ("B1", "B5a"):
        return rows
    hard = [r for r in rows if r["difficulty"] == "hard"]
    if run == "B8b":
        return [r for r in hard if cache["B8b"][r["id"]] < 8]
    return hard
