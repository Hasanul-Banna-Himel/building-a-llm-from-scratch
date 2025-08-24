# Day 7 — Self-Attention

Today’s Progress:
- Implemented **scaled dot-product attention** in PyTorch.
- Added multi-head attention support.
- Verified outputs with toy example.

Notes:
- Attention(Q, K, V) = softmax(QK^T / √d_k) V
- Scaling prevents large dot-products.
- Multi-head → parallel subspaces.

Tomorrow: Build **Encoder + Decoder stack**.
