# GPT-2 in PyTorch

A from-scratch PyTorch implementation of the GPT-2 (124M) architecture, with pretraining, loading of OpenAI's pretrained weights, spam classification fine-tuning and instruction fine-tuning.

## Structure

```
gpt2/
    config.py          model configurations
    model.py           multi-head attention, transformer block, GPTModel
    generation.py      tokenization helpers and text generation
    data.py            pretraining dataset and dataloader
    train.py           loss functions and training loop
    weights.py         download OpenAI GPT-2 checkpoints and load them into GPTModel
    classification.py  SMS spam dataset, classifier head, training and inference
    instruction.py     instruction dataset, collate function, response generation
    plotting.py        loss and accuracy plots
pretrain.py
generate.py
finetune_classifier.py
finetune_instruction.py
data/the-verdict.txt
```

## Setup

```bash
pip install -r requirements.txt
```

TensorFlow is only needed to read OpenAI's original checkpoints.

## Usage

Pretrain GPT-2 (124M) from scratch on `data/the-verdict.txt`:

```bash
python pretrain.py --epochs 10
```

Generate text with OpenAI's pretrained weights, or with your own checkpoint:

```bash
python generate.py --model_size 124M --prompt "Every effort moves you"
python generate.py --checkpoint outputs/model.pth
```

Fine-tune for SMS spam classification:

```bash
python finetune_classifier.py --model_size 124M --epochs 5
```

Instruction fine-tune:

```bash
python finetune_instruction.py --model_size 355M --epochs 2
```

Checkpoints, plots and generated responses are written to `outputs/`. OpenAI weights are downloaded to `models/gpt2/`.


