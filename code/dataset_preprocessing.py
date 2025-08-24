import os
import torch
from typing import Tuple
from .tokenizer import CharTokenizer, BPETokenizer


def load_text(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_tokenizer(text: str, kind: str = "char", bpe_vocab_size: int = 256):
    if kind == "char":
        return CharTokenizer(text)
    elif kind == "bpe":
        tok = BPETokenizer(vocab_size=bpe_vocab_size)
        tok.train(text)
        return tok
    else:
        raise ValueError("tokenizer kind must be 'char' or 'bpe'")


def encode_all(text: str, tok) -> torch.Tensor:
    ids = tok.encode(text)
    return torch.tensor(ids, dtype=torch.long)


def make_split(data: torch.Tensor, split: float = 0.9) -> Tuple[torch.Tensor, torch.Tensor]:
    n = data.size(0)
    n_train = int(n * split)
    return data[:n_train], data[n_train:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: torch.device):
    """
    Randomly sample batch_size chunks of length block_size from data for LM training.
    Returns x, y each of shape (B, T).
    """
    n = max(1, data.size(0) - block_size - 1)
    idx = torch.randint(0, n, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in idx])
    y = torch.stack([data[i+1:i+1+block_size] for i in idx])
    return x.to(device), y.to(device)
