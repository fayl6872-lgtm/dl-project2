"""Rebuild the retained worked solutions from the original training rows only."""

import random
import re
from collections import defaultdict

PRODUCT = re.compile(r"(\d)(\d) \* (\d)(\d) - (\d+)")
# These rows had no accepted intermediate result in the original annotation pass.
# They remain eligible for GRPO.
SKIPPED = {"train_0162", "train_0994", "train_1593"}


def family_and_group(expr):
    numbers = tuple(map(int, re.findall(r"\d+", expr)))
    if PRODUCT.fullmatch(expr):
        return "product-minus", tuple(sorted(numbers[:2])) + numbers[2:]
    if "(" in expr:
        return "difference-product", numbers
    if len(numbers) == 3:
        return "sum-product", numbers[:1] + tuple(sorted(numbers[1:]))
    if "+" in expr:
        return "plus", tuple(sorted(numbers))
    if "-" in expr:
        return "minus", numbers
    return "times", tuple(sorted(numbers))


def split(rows):
    """The same 60 groups per expression family were held out for all A9 stages."""
    groups = defaultdict(set)
    for row in rows:
        family, key = family_and_group(row["expression"])
        groups[family].add(key)
    rng = random.Random(171)
    reserved = set()
    for family in sorted(groups):
        reserved.update((family, k) for k in rng.sample(sorted(groups[family]), 60))
    fit, held = [], []
    for row in rows:
        (held if family_and_group(row["expression"]) in reserved else fit).append(row)
    rng.shuffle(held)
    assert (len(fit), len(held)) == (1440, 360)
    return fit, held


def columns(match, style, answer):
    a, b, c, d, e = map(int, match.groups())
    unit, left, right, high = b * d, a * d, b * c, a * c
    comp = 100 - e
    lines = [f"100-{e}={comp}", f"{b}*{d}={unit}"]
    # In the first stage the two digits of (100 - e) enter separately.
    add = comp % 10 if style == "control" else comp
    ones = unit + add
    lines += [f"{unit}+{add}={ones} [{ones%10}]", f"{a}*{d}={left}"]
    carry = ones // 10
    if style == "carry_first":
        lines += [f"{left}+{carry}={left+carry}", f"{b}*{c}={right}"]
        x, y = left + carry, right
    else:
        lines += [f"{b}*{c}={right}", f"{left}+{right}={left+right}"]
        if style == "control":
            lines.append(f"{comp//10}+{carry}={comp//10+carry}")
            carry += comp // 10
        x, y = left + right, carry
    middle = x + y
    digits = f"{middle%10}{ones%10}"
    upper = high + middle // 10
    assert int(f"{upper-1}{digits}") == int(answer)
    lines += [
        f"{x}+{y}={middle} [{digits}]",
        f"{a}*{c}={high}",
        f"{high}+{middle//10}={upper}",
        f"{upper}-1={upper-1}",
    ]
    if style != "control":
        lines.append(f"{upper-1}|{digits}={answer}")
    return lines


def target(row, style):
    if not row["id"].startswith("train_"):
        raise ValueError("Worked targets require a training row")
    if row["id"] in SKIPPED:
        return None
    expr, ans = row["expression"], row["answer"]
    match = PRODUCT.fullmatch(expr)
    numbers = list(map(int, re.findall(r"\d+", expr)))
    if match:
        lines = columns(match, style, ans)
    elif "*" not in expr:
        lines = [f"{expr} = {ans}"]
    elif "+" in expr:
        a, b, c = numbers
        lines = [f"{b} * {c} = {b*c}", f"{b*c} + {a} = {ans}"]
    else:
        lines = []
        if "(" in expr:
            a, b, k = numbers
            n = a - b
            lines.append(f"{a} - {b} = {n}")
        else:
            n, k = numbers
        if n < 10:
            lines.append(f"{n} * {k} = {ans}")
        else:
            tens, units = divmod(n, 10)
            hi, lo = k * tens, k * units
            lines += [f"{k} * {tens} = {hi}", f"{k} * {units} = {lo}", f"{hi} + {lo//10} = {hi+lo//10}"]
    return "\n".join(lines + [f"FINAL: {ans}"])
