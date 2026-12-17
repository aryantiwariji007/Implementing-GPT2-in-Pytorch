import argparse
import os
import time

import tiktoken
import torch

from gpt2.config import GPT_CONFIG_124M
from gpt2.data import create_dataloader_v1, load_text
from gpt2.generation import generate, text_to_token_ids, token_ids_to_text
from gpt2.model import GPTModel
from gpt2.plotting import plot_values
from gpt2.train import train_model_simple


def main(args):
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")
    cfg = GPT_CONFIG_124M

    text_data = load_text(args.data)
    split_idx = int(args.train_ratio * len(text_data))
    train_data, val_data = text_data[:split_idx], text_data[split_idx:]

    train_loader = create_dataloader_v1(
        train_data, batch_size=args.batch_size, max_length=cfg["context_length"],
        stride=cfg["context_length"], shuffle=True, drop_last=True)
    val_loader = create_dataloader_v1(
        val_data, batch_size=args.batch_size, max_length=cfg["context_length"],
        stride=cfg["context_length"], shuffle=False, drop_last=False)

    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    start_time = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=5, eval_iter=5,
        start_context=args.prompt, tokenizer=tokenizer)
    print(f"Training completed in {(time.time() - start_time) / 60:.2f} minutes")

    os.makedirs(args.output_dir, exist_ok=True)
    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    plot_values(epochs_tensor, tokens_seen, train_losses, val_losses,
                save_path=os.path.join(args.output_dir, "pretrain-loss.pdf"))

    torch.save(model.state_dict(), os.path.join(args.output_dir, "model.pth"))

    model.eval()
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(args.prompt, tokenizer).to(device),
        max_new_tokens=25,
        context_size=cfg["context_length"],
        top_k=25,
        temperature=1.4,
    )
    print(token_ids_to_text(token_ids, tokenizer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain GPT-2 (124M) from scratch")
    parser.add_argument("--data", default="data/the-verdict.txt")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--prompt", default="Every effort moves you")
    main(parser.parse_args())
