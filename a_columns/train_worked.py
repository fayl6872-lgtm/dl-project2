"""Supervised warm start with prompt and padding tokens masked."""

import random
import torch
from train_predict import SEED, prompt


def supervised(model, tok, rows, targets, params, epochs, learning_rate=1e-4):
    print(f"Trainable parameters: {sum(v.numel() for v in params):,}", flush=True)
    encoded = []
    for row in rows:
        if row["id"] in targets:
            x = tok.encode(prompt(tok, row), add_special_tokens=False)
            y = tok.encode(targets[row["id"]], add_special_tokens=False) + [tok.eos_token_id]
            encoded.append((x + y, [-100] * len(x) + y))
    rng = random.Random(SEED)
    opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01)
    history = []
    model.train()
    for epoch in range(epochs):
        rng.shuffle(encoded)
        for start in range(0, len(encoded), 16):
            items = encoded[start : start + 16]
            width = max(len(x) for x, _ in items)
            ids = torch.tensor(
                [x + [tok.pad_token_id] * (width - len(x)) for x, _ in items], device=model.device
            )
            mask = torch.tensor(
                [[1] * len(x) + [0] * (width - len(x)) for x, _ in items], device=model.device
            )
            labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in items], device=model.device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            history.append(loss.item())
        print("SFT epoch", epoch + 1, "last loss", history[-1], flush=True)
    return history
