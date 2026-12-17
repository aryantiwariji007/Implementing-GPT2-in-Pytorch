import argparse

import tiktoken
import torch

from gpt2.config import GPT_CONFIG_124M
from gpt2.generation import generate, text_to_token_ids, token_ids_to_text
from gpt2.model import GPTModel
from gpt2.weights import load_pretrained_gpt2


def main(args):
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")

    if args.checkpoint:
        cfg = GPT_CONFIG_124M
        model = GPTModel(cfg)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    else:
        model, cfg = load_pretrained_gpt2(args.model_size, args.models_dir)

    model.to(device)
    model.eval()

    token_ids = generate(
        model=model,
        idx=text_to_token_ids(args.prompt, tokenizer).to(device),
        max_new_tokens=args.max_new_tokens,
        context_size=cfg["context_length"],
        top_k=args.top_k,
        temperature=args.temperature,
    )
    print(token_ids_to_text(token_ids, tokenizer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text with OpenAI GPT-2 weights or a local checkpoint")
    parser.add_argument("--prompt", default="Every effort moves you")
    parser.add_argument("--model_size", default="124M", choices=["124M", "355M", "774M", "1558M"])
    parser.add_argument("--models_dir", default="models/gpt2")
    parser.add_argument("--checkpoint", default=None, help="path to a model.pth saved by pretrain.py")
    parser.add_argument("--max_new_tokens", type=int, default=25)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    main(parser.parse_args())
