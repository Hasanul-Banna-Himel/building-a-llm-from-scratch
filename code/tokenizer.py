from collections import Counter
from typing import List, Tuple, Dict


class CharTokenizer:
    """Simple character-level tokenizer with <pad> and <unk>."""
    def __init__(self, text: str):
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        special = [self.pad_token, self.unk_token]
        vocab_chars = sorted(set(text))
        self.vocab = special + vocab_chars
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, s: str) -> List[int]:
        u = self.stoi[self.unk_token]
        return [self.stoi.get(ch, u) for ch in s]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos.get(i, "") for i in ids)

    def to_state(self) -> Dict:
        return {"type": "char", "vocab": self.vocab}

    @staticmethod
    def from_state(state: Dict) -> "CharTokenizer":
        tok = object.__new__(CharTokenizer)
        tok.pad_token = "<pad>"
        tok.unk_token = "<unk>"
        tok.vocab = state["vocab"]
        tok.stoi = {ch: i for i, ch in enumerate(tok.vocab)}
        tok.itos = {i: ch for ch, i in tok.stoi.items()}
        return tok


class BPETokenizer:
    """
    Minimal, educational BPE tokenizer.
    Not optimized; best for tiny demos.
    """
    def __init__(self, vocab_size: int = 256, unk_token: str = "<unk>"):
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.merges: Dict[Tuple[str, str], str] = {}
        self.stoi: Dict[str, int] = {}
        self.itos: Dict[int, str] = {}

    @staticmethod
    def _word_to_symbols(word: str) -> List[str]:
        return list(word) + ["</w>"]

    def _get_stats(self, corpus: List[List[str]]) -> Counter:
        pairs = Counter()
        for tokens in corpus:
            for i in range(len(tokens) - 1):
                pairs[(tokens[i], tokens[i + 1])] += 1
        return pairs

    def _merge_once(self, corpus: List[List[str]], pair: Tuple[str, str]) -> List[List[str]]:
        a, b = pair
        merged = f"{a}{b}"
        out = []
        for tokens in corpus:
            i = 0
            new = []
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == a and tokens[i+1] == b:
                    new.append(merged)
                    i += 2
                else:
                    new.append(tokens[i])
                    i += 1
            out.append(new)
        return out

    def train(self, text: str, vocab_size: int = None):
        if vocab_size is not None:
            self.vocab_size = vocab_size

        words = text.strip().split()
        corpus = [self._word_to_symbols(w) for w in words]

        # initial symbol set
        symbols = Counter()
        for w in corpus:
            symbols.update(w)
        # merges
        while len(symbols) < self.vocab_size:
            stats = self._get_stats(corpus)
            if not stats:
                break
            pair, _ = stats.most_common(1)[0]
            corpus = self._merge_once(corpus, pair)
            merged = f"{pair[0]}{pair[1]}"
            symbols[merged] += 1
            self.merges[pair] = merged

        # build vocab dicts
        all_syms = list(symbols.keys())
        if self.unk_token not in all_syms:
            all_syms.append(self.unk_token)
        self.stoi = {s: i for i, s in enumerate(all_syms)}
        self.itos = {i: s for s, i in self.stoi.items()}

    def _apply_merges_greedy(self, tokens: List[str]) -> List[str]:
        changed = True
        while changed:
            changed = False
            i = 0
            new = []
            while i < len(tokens):
                if i < len(tokens)-1 and (tokens[i], tokens[i+1]) in self.merges:
                    new.append(self.merges[(tokens[i], tokens[i+1])])
                    i += 2
                    changed = True
                else:
                    new.append(tokens[i])
                    i += 1
            tokens = new
        return tokens

    def encode(self, s: str) -> List[int]:
        if not self.stoi:
            raise ValueError("BPETokenizer not trained.")
        ids = []
        u = self.stoi.get(self.unk_token)
        for w in s.strip().split():
            toks = self._apply_merges_greedy(self._word_to_symbols(w))
            ids.extend(self.stoi.get(t, u) for t in toks)
        return ids

    def decode(self, ids: List[int]) -> str:
        if not self.itos:
            return ""
        toks = [self.itos[i] for i in ids if i in self.itos]
        words, buf = [], []
        for t in toks:
            if t == "</w>":
                words.append("".join(buf)); buf = []
            elif t.endswith("</w>"):
                words.append(t[:-4])
            else:
                buf.append(t)
        if buf:
            words.append("".join(buf))
        return " ".join(words)

    def to_state(self) -> Dict:
        return {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "unk_token": self.unk_token,
            "merges": list(self.merges.items()),
            "stoi": self.stoi,
        }

    @staticmethod
    def from_state(state: Dict) -> "BPETokenizer":
        tok = BPETokenizer(vocab_size=state["vocab_size"], unk_token=state["unk_token"])
        tok.merges = dict(state["merges"])
        tok.stoi = state["stoi"]
        tok.itos = {i: s for s, i in tok.stoi.items()}
        return tok


def tokenizer_from_state(state: Dict):
    t = state.get("type")
    if t == "char":
        return CharTokenizer.from_state(state)
    elif t == "bpe":
        return BPETokenizer.from_state(state)
    else:
        raise ValueError(f"Unknown tokenizer type in state: {t}")
