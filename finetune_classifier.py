import argparse
import os
import time

import tiktoken
import torch
from torch.utils.data import DataLoader

from gpt2.classification import (
    SpamDataset,
    calc_accuracy_loader,
    classify_text,
    prepare_model_for_classification,
    prepare_spam_csvs,
    train_classifier_simple,
)
from gpt2.plotting import plot_values
from gpt2.weights import load_pretrained_gpt2


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")

    paths = prepare_spam_csvs(args.data_dir)
    train_dataset = SpamDataset(paths["train"], tokenizer, max_length=None)
    val_dataset = SpamDataset(paths["validation"], tokenizer, max_length=train_dataset.max_length)
    test_dataset = SpamDataset(paths["test"], tokenizer, max_length=train_dataset.max_length)

    torch.manual_seed(123)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, drop_last=False)

    model, cfg = load_pretrained_gpt2(args.model_size, args.models_dir)
    assert train_dataset.max_length <= cfg["context_length"]

    torch.manual_seed(123)
    model = prepare_model_for_classification(model, cfg["emb_dim"], num_classes=2)
    model.to(device)

    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    start_time = time.time()
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=50, eval_iter=5)
    print(f"Training completed in {(time.time() - start_time) / 60:.2f} minutes")

    os.makedirs(args.output_dir, exist_ok=True)
    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))
    plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses,
                x2_label="Examples seen", save_path=os.path.join(args.output_dir, "classifier-loss.pdf"))

    epochs_tensor = torch.linspace(0, args.epochs, len(train_accs))
    examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))
    plot_values(epochs_tensor, examples_seen_tensor, train_accs, val_accs, label="accuracy",
                x2_label="Examples seen", save_path=os.path.join(args.output_dir, "classifier-accuracy.pdf"))

    print(f"Training accuracy: {calc_accuracy_loader(train_loader, model, device) * 100:.2f}%")
    print(f"Validation accuracy: {calc_accuracy_loader(val_loader, model, device) * 100:.2f}%")
    print(f"Test accuracy: {calc_accuracy_loader(test_loader, model, device) * 100:.2f}%")

    torch.save(model.state_dict(), os.path.join(args.output_dir, "spam_classifier.pth"))

    examples = [
        "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
        "Hey, just wanted to check if we're still on for dinner tonight? Let me know!",
    ]
    for text in examples:
        print(f"{text}\n -> {classify_text(text, model, tokenizer, device, max_length=train_dataset.max_length)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 as an SMS spam classifier")
    parser.add_argument("--model_size", default="124M", choices=["124M", "355M", "774M", "1558M"])
    parser.add_argument("--models_dir", default="models/gpt2")
    parser.add_argument("--data_dir", default="data/sms_spam_collection")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    main(parser.parse_args())
