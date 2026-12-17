import json
import os
from tempfile import TemporaryDirectory

import numpy as np
import requests
import torch
from tqdm import tqdm

ALLOWED_SIZES = ("124M", "355M", "774M", "1558M")
SOURCES = {
    "openai": "https://openaipublic.blob.core.windows.net/gpt-2/models",
    "hf": "https://huggingface.co/rasbt/gpt2-tensorflow/resolve/main",
    "backblaze": "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2",
}
FILENAMES = [
    "checkpoint", "encoder.json", "hparams.json",
    "model.ckpt.data-00000-of-00001", "model.ckpt.index",
    "model.ckpt.meta", "vocab.bpe",
]


def download_and_load_gpt2(model_size, models_dir, source=None):
    import tensorflow as tf

    if model_size not in ALLOWED_SIZES:
        raise ValueError(f"Model size not in {ALLOWED_SIZES}")
    if source is not None and source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}. Choose from {tuple(SOURCES)}.")

    model_dir = os.path.join(models_dir, model_size)
    base_urls = list(SOURCES.values()) if source is None else [SOURCES[source]]

    os.makedirs(model_dir, exist_ok=True)
    for filename in FILENAMES:
        urls = [f"{base_url}/{model_size}/{filename}" for base_url in base_urls]
        download_file(urls, os.path.join(model_dir, filename))

    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    with open(os.path.join(model_dir, "hparams.json"), "r", encoding="utf-8") as f:
        settings = json.load(f)
    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)
    return settings, params


def download_file(urls, destination):
    file_size = None
    for i, url in enumerate(urls):
        try:
            with requests.get(url, stream=True, timeout=60, headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                file_size = int(response.headers.get("Content-Length", 0))
                if file_size and os.path.isfile(destination) and os.path.getsize(destination) == file_size:
                    print(f"File already exists and is up-to-date: {destination}")
                    return

                with TemporaryDirectory(dir=os.path.dirname(os.path.abspath(destination))) as tmp_dir:
                    tmp_path = os.path.join(tmp_dir, "download")
                    desc = os.path.basename(destination)
                    with open(tmp_path, "wb") as file, tqdm(total=file_size, unit="iB", unit_scale=True, desc=desc) as bar:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            file.write(chunk)
                            bar.update(len(chunk))
                        if file_size and file.tell() != file_size:
                            raise requests.exceptions.ChunkedEncodingError(f"Incomplete download from {url}")
                    os.replace(tmp_path, destination)
                return
        except requests.exceptions.RequestException:
            if i + 1 == len(urls):
                if file_size is None and os.path.isfile(destination):
                    print(f"Could not verify the download online. Using local file: {destination}")
                    return
                raise
            print(f"Download from {url} failed. Trying {urls[i + 1]}.")


def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):
    import tensorflow as tf

    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    for name, _ in tf.train.list_variables(ckpt_path):
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))
        variable_name_parts = name.split("/")[1:]

        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})

        target_dict[variable_name_parts[-1]] = variable_array

    return params


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    for b, block_params in enumerate(params["blocks"]):
        block = gpt.trf_blocks[b]

        q_w, k_w, v_w = np.split(block_params["attn"]["c_attn"]["w"], 3, axis=-1)
        block.att.W_query.weight = assign(block.att.W_query.weight, q_w.T)
        block.att.W_key.weight = assign(block.att.W_key.weight, k_w.T)
        block.att.W_value.weight = assign(block.att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(block_params["attn"]["c_attn"]["b"], 3, axis=-1)
        block.att.W_query.bias = assign(block.att.W_query.bias, q_b)
        block.att.W_key.bias = assign(block.att.W_key.bias, k_b)
        block.att.W_value.bias = assign(block.att.W_value.bias, v_b)

        block.att.out_proj.weight = assign(block.att.out_proj.weight, block_params["attn"]["c_proj"]["w"].T)
        block.att.out_proj.bias = assign(block.att.out_proj.bias, block_params["attn"]["c_proj"]["b"])

        block.ff.layers[0].weight = assign(block.ff.layers[0].weight, block_params["mlp"]["c_fc"]["w"].T)
        block.ff.layers[0].bias = assign(block.ff.layers[0].bias, block_params["mlp"]["c_fc"]["b"])
        block.ff.layers[2].weight = assign(block.ff.layers[2].weight, block_params["mlp"]["c_proj"]["w"].T)
        block.ff.layers[2].bias = assign(block.ff.layers[2].bias, block_params["mlp"]["c_proj"]["b"])

        block.norm1.scale = assign(block.norm1.scale, block_params["ln_1"]["g"])
        block.norm1.shift = assign(block.norm1.shift, block_params["ln_1"]["b"])
        block.norm2.scale = assign(block.norm2.scale, block_params["ln_2"]["g"])
        block.norm2.shift = assign(block.norm2.shift, block_params["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])


def load_pretrained_gpt2(model_size="124M", models_dir="models/gpt2"):
    from .config import get_openai_config
    from .model import GPTModel

    cfg = get_openai_config(model_size)
    _, params = download_and_load_gpt2(model_size=model_size, models_dir=models_dir)
    model = GPTModel(cfg)
    load_weights_into_gpt(model, params)
    model.eval()
    return model, cfg
