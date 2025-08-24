# Day 2 — Character Tokenizer

Today’s Progress:
- Implemented a **CharTokenizer** (`code/tokenizer.py`).
- Encodes each unique character into an integer ID.
- Tested with "hello" → [1, 2, 3, 3, 4].

Notes:
- Character-level models are simple but inefficient.
- Vocab size = number of unique characters in dataset.
- They struggle with longer dependencies.

Tomorrow: Implement a **Byte Pair Encoding (BPE) tokenizer**.
