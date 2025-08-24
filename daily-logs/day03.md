# Day 3 — BPE Tokenizer 

Today’s Progress:
- Implemented a basic **Byte Pair Encoding (BPE)** tokenizer.
- Built vocab by merging most frequent character pairs.
- Compared performance with char-level tokenizer.

Notes:
- BPE reduces sequence length → faster training.
- Used in GPT-2 and many modern LLMs.
- Example: "low low lower" → merges common subwords.

Tomorrow: Prepare a **tiny dataset** for training.
