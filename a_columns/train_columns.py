"""Decode settings used by full_arch.py and the original column submissions."""

import train_predict as p


def configure():
    p.LIMIT = 128
    base, tok = p.load_base()
    base.generation_config.repetition_penalty = 1.0
    return base, tok


def predict(adapter, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    # Inference performs only prompt formatting, greedy decoding, parsing and export.
    original = p.load_base

    def neutral_base():
        m, t = original()
        m.generation_config.repetition_penalty = 1.0
        return m, t

    p.load_base = neutral_base
    try:
        p.predict(adapter, output)
    finally:
        p.load_base = original
