import argparse
import torch

from .model import TransformerLM
from .tokenizer import tokenizer_from_state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--prompt", type=str, default="Hello")
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt["config"]
    tok_state = ckpt["tokenizer"]
    tok = tokenizer_from_state(tok_state)

    model = TransformerLM(**config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prompt_ids = tok.encode(args.prompt) or [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k
        )

    gen_ids = out[0].tolist()
    text = tok.decode(gen_ids)
    print(text)


if __name__ == "__main__":
    main()
