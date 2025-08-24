import os
import json
import math
import argparse
from tqdm import trange

import torch
import torch.nn as nn
import torch.optim as optim

from .dataset_preprocessing import load_text, build_tokenizer, encode_all, make_split, get_batch
from .model import TransformerLM


def save_checkpoint(path, model, optimizer, step, config, tokenizer_state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "config": config,
        "tokenizer": tokenizer_state,
    }, path)
    print(f"[✓] Saved checkpoint -> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, required=True, help="Path to text file")
    p.add_argument("--tokenizer", type=str, default="char", choices=["char", "bpe"])
    p.add_argument("--bpe_vocab_size", type=int, default=256)

    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--max_steps", type=int, default=2000)

    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--checkpoint", type=str, default="checkpoints/mini-lm.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # data & tokenizer
    text = load_text(args.data_path)
    tok = build_tokenizer(text, kind=args.tokenizer, bpe_vocab_size=args.bpe_vocab_size)
    data = encode_all(text, tok)
    train_ids, val_ids = make_split(data, split=0.9)

    # model
    model = TransformerLM(
        vocab_size=getattr(tok, "vocab_size", len(getattr(tok, "stoi", {}))),
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)

    # optimizer & loss
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    # cosine schedule with warmup
    def lr_schedule(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    step = 0
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        pbar = trange(args.max_steps, desc=f"Epoch {epoch+1}/{args.epochs}")
        for _ in pbar:
            step += 1
            x, y = get_batch(train_ids, args.block_size, args.batch_size, device)
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            for g in optimizer.param_groups:
                g["lr"] = args.lr * lr_schedule(step)
            optimizer.step()

            if step % 100 == 0:
                pbar.set_postfix(loss=f"{loss.item():.3f}")

        # validation
        model.eval()
        with torch.no_grad():
            xv, yv = get_batch(val_ids, args.block_size, args.batch_size, device)
            logits = model(xv)
            val_loss = criterion(logits.view(-1, logits.size(-1)), yv.view(-1)).item()

        print(f"[epoch {epoch+1}] val_loss: {val_loss:.3f}")

        if val_loss < best_val:
            best_val = val_loss
            config = {
                "vocab_size": model.vocab_size,
                "block_size": model.block_size,
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_layers": args.n_layers,
                "dropout": args.dropout,
            }
            tokenizer_state = tok.to_state()
            save_checkpoint(args.checkpoint, model, optimizer, step, config, tokenizer_state)

    print("Training complete.")


if __name__ == "__main__":
    main()
