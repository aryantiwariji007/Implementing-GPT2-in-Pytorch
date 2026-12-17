import argparse
import json
import os
import time
from functools import partial

import tiktoken
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from gpt2.instruction import (
    InstructionDataset,
    custom_collate_fn,
    download_and_load_file,
    format_input,
    generate_response,
    split_data,
)
from gpt2.plotting import plot_values
from gpt2.train import calc_loss_loader, train_model_simple
from gpt2.weights import load_pretrained_gpt2


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")

    data = download_and_load_file(args.data)
    train_data, val_data, test_data = split_data(data)
    print(f"Train: {len(train_data)} | Validation: {len(val_data)} | Test: {len(test_data)}")

    collate_fn = partial(custom_collate_fn, device=device, allowed_max_length=1024)

    torch.manual_seed(123)
    train_loader = DataLoader(InstructionDataset(train_data, tokenizer), batch_size=args.batch_size,
                              shuffle=True, drop_last=True, collate_fn=collate_fn)
    val_loader = DataLoader(InstructionDataset(val_data, tokenizer), batch_size=args.batch_size,
                            shuffle=False, drop_last=False, collate_fn=collate_fn)

    model, cfg = load_pretrained_gpt2(args.model_size, args.models_dir)
    model.to(device)

    torch.manual_seed(123)
    with torch.no_grad():
        print("Initial training loss:", calc_loss_loader(train_loader, model, device, num_batches=5))
        print("Initial validation loss:", calc_loss_loader(val_loader, model, device, num_batches=5))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    start_time = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=5, eval_iter=5,
        start_context=format_input(val_data[0]), tokenizer=tokenizer)
    print(f"Training completed in {(time.time() - start_time) / 60:.2f} minutes")

    os.makedirs(args.output_dir, exist_ok=True)
    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    plot_values(epochs_tensor, tokens_seen, train_losses, val_losses,
                save_path=os.path.join(args.output_dir, "instruction-loss.pdf"))

    model_path = os.path.join(args.output_dir, f"gpt2-{args.model_size}-sft.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved as {model_path}")

    torch.manual_seed(123)
    for entry in tqdm(test_data, total=len(test_data)):
        entry["model_response"] = generate_response(
            model, entry, tokenizer, device, context_size=cfg["context_length"])

    responses_path = os.path.join(args.output_dir, "instruction-data-with-response.json")
    with open(responses_path, "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=4)

    for entry in test_data[:3]:
        print(format_input(entry))
        print(f"\nCorrect response:\n>> {entry['output']}")
        print(f"\nModel response:\n>> {entry['model_response']}")
        print("-" * 40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Instruction fine-tune GPT-2")
    parser.add_argument("--model_size", default="355M", choices=["124M", "355M", "774M", "1558M"])
    parser.add_argument("--models_dir", default="models/gpt2")
    parser.add_argument("--data", default="data/instruction-data.json")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    main(parser.parse_args())
