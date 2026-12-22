"""
Data-Parallel LoRA Step Benchmark (Windows & AMD A8 CPU Nodes)
==============================================================

Measures the exact real cost of **1 full LoRA training step** (forward +
backward + AdamW update) on a single CPU machine holding the ENTIRE
`gemma-4-e2b-it` model using:
  - `Gemma4ForCausalLM` (text-only, skips 0.89 GiB vision/audio encoders)
  - Direct disk-backed Per-Layer Embeddings (`seek()`/`read()`, saves 4.38 GiB)
  - INT4 weight-only quantized Linear layers (saves 2.60 GiB -> fits in ~2.5 GiB RSS!)
  - Trainable FP32 LoRA adapters (r=8, alpha=16.0) on q/o/gate/up/down projections

Used to benchmark **Approach 3 (Equal Data Parallel)** and
**Approach 4 (Weighted Data Parallel)** against:
  - Approach 1: Solo `mac-mini` MLX BF16 LoRA (`2.53s/step`)
  - Approach 2: 3-Node Pipeline Parallel (`36.5s/step`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoProcessor
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4ForCausalLM,
    Gemma4TextRotaryEmbedding,
)

from quantized_inference import (
    DirectSafetensorsReader,
    DiskBackedScaledEmbedding,
    WeightOnlyQuantLinear,
    _set_module_by_name,
    _set_param_or_buffer,
    rss_gib,
)

DEFAULT_MODEL_PATH = Path.home() / "downloaded_models" / "gemma-4-e2b-it"
DEFAULT_DATASET_PATH = Path(__file__).parent / "custom_trigger_dataset.jsonl"
LORA_TARGETS = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class QuantLoRALinear(nn.Module):
    """Frozen INT4/INT8 base linear + trainable FP32 LoRA adapter."""

    def __init__(self, quant_linear: WeightOnlyQuantLinear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = quant_linear
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, quant_linear.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(quant_linear.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 1 QLoRA training step on a CPU node.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t0 = time.perf_counter()

    processor = AutoProcessor.from_pretrained(args.model_path)
    config = AutoConfig.from_pretrained(args.model_path)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "eager"

    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)

    reader = DirectSafetensorsReader(args.model_path / "model.safetensors")
    st_keys = reader.keys()

    ple_scale = model.model.embed_tokens_per_layer.scalar_embed_scale
    model.model.embed_tokens_per_layer = DiskBackedScaledEmbedding(
        reader=reader,
        tensor_name="model.language_model.embed_tokens_per_layer.weight",
        embed_scale=ple_scale,
        dtype=torch.bfloat16,
    )
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(text_cfg)

    embed_w = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16)
    embed_scale = model.model.embed_tokens.scalar_embed_scale
    model.model.embed_tokens.weight = nn.Parameter(embed_w, requires_grad=False)
    model.model.embed_tokens.register_buffer(
        "embed_scale", torch.tensor(embed_scale, dtype=torch.bfloat16), persistent=False
    )
    model.lm_head.weight = model.model.embed_tokens.weight

    linear_names = [
        name for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name != "lm_head"
    ]
    lora_params: list[nn.Parameter] = []
    for name in linear_names:
        st_key = name.replace("model.", "model.language_model.", 1) + ".weight"
        w = reader.get_tensor(st_key)
        q_mod = WeightOnlyQuantLinear(w, bits=args.bits, bias=None)
        del w
        if name.split(".")[-1] in LORA_TARGETS:
            wrapped = QuantLoRALinear(q_mod, r=args.lora_r, alpha=args.lora_alpha)
            _set_module_by_name(model, name, wrapped)
            lora_params.extend([wrapped.lora_A, wrapped.lora_B])
        else:
            _set_module_by_name(model, name, q_mod)

    for name, _ in list(model.named_parameters()):
        if "lora_" in name or name.startswith(("model.embed_tokens.", "lm_head.")):
            continue
        st_key = name.replace("model.", "model.language_model.", 1)
        if st_key in st_keys:
            _set_param_or_buffer(model, name, reader.get_tensor(st_key).to(torch.bfloat16), is_buffer=False)

    for name, _ in list(model.named_buffers()):
        if "layer_scalar" in name:
            st_key = name.replace("model.", "model.language_model.", 1)
            if st_key in st_keys:
                _set_param_or_buffer(model, name, reader.get_tensor(st_key).to(torch.bfloat16), is_buffer=True)

    model.eval()
    load_s = time.perf_counter() - t0
    n_lora = sum(p.numel() for p in lora_params)
    print(f"Loaded full INT{args.bits} + LoRA ({n_lora:,} params) in {load_s:.2f}s | RSS={rss_gib():.2f} GiB", flush=True)

    # Encode first example from dataset
    ex = json.loads(args.dataset.read_text(encoding="utf-8").splitlines()[0])
    msgs = ex["messages"]
    tools = ex.get("tools") or None
    first_asst = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    prompt_ids = processor.apply_chat_template(
        msgs[:first_asst], tools=tools, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, enable_thinking=False,
    )["input_ids"]
    full_ids = processor.apply_chat_template(
        msgs, tools=tools, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=False, enable_thinking=False,
    )["input_ids"]
    labels = full_ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    seq_len = full_ids.shape[1]

    optimizer = torch.optim.AdamW(lora_params, lr=2e-4)
    times = []
    for step in range(1, args.steps + 1):
        ts = time.perf_counter()
        out = model(input_ids=full_ids, labels=labels, use_cache=False)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        dt = time.perf_counter() - ts
        times.append(dt)
        print(f"  Step {step}/{args.steps} ({seq_len} tok) | loss={loss.item():.4f} | time={dt:.2f}s | RSS={rss_gib():.2f} GiB", flush=True)

    reader.close()
    print(f"Average step time: {sum(times)/len(times):.2f}s/step ({seq_len} tok)", flush=True)


if __name__ == "__main__":
    main()
