"""
Inference With Merged Distributed LoRA Adapters (PyTorch / MPS)
===============================================================

After running 3-node distributed LoRA fine-tuning, each machine saves its own
tiny shard of trainable matrices (`lora_A`, `lora_B`):
  - Stage 0 (mac-mini): `tool_lora_layers_0_15.pt`
  - Stage 1 (windows) : `tool_lora_layers_15_23.pt`  (scp to mac-mini)
  - Stage 2 (amd-a8)  : `tool_lora_layers_23_35.pt`  (scp to mac-mini)

Because LoRA is purely linear:
    W_merged = W_frozen + (alpha / r) * (lora_B @ lora_A)

this script merges all 3 shards directly into the base `AutoModelForMultimodalLM`
weights in memory — giving you **zero extra inference latency** compared to the
unmodified base model!

Usage (on mac-mini):
  python tool_lora_inference.py \
      --adapters tool_lora_layers_0_15.pt tool_lora_layers_15_23.pt tool_lora_layers_23_35.pt \
      --lora-r 8 --lora-alpha 16 \
      --prompt "How much free RAM and disk space does this computer have right now?"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, GenerationConfig

DEFAULT_MODEL_PATH = Path.home() / "Documents/git/downloaded_models/gemma-4-e2b-it"
DEFAULT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_system_stats",
            "description": "Get live CPU usage, RAM, disk space, OS, and hostname of the local Windows machine.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate an arithmetic math expression like '17 * 23' or '(1024 / 8) ** 2'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression to evaluate."}
                },
                "required": ["expression"],
            },
        },
    },
]


def merge_lora_shards(model: torch.nn.Module, adapter_paths: list[Path], r: int, alpha: float) -> int:
    """
    Merge `lora_A` / `lora_B` tensors from all pipeline-parallel shards directly
    into `model.model.language_model.layers.{i}.*.weight`.

    Key format saved by `lora_coordinator.py` / `lora_worker.py`:
      - Stage 0 (`nn.ModuleList` indexed 0..14):  `0.self_attn.q_proj.lora_A`
      - Workers (`nn.ModuleDict` keyed "15".."34"): `15.self_attn.q_proj.lora_A`
    Both map cleanly to `model.language_model.layers.{layer_idx}.{subpath}`!
    """
    scaling = alpha / r
    named_modules = dict(model.named_modules())
    merged_count = 0

    for path in adapter_paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        # Group pairs of (lora_A, lora_B) by module prefix
        prefixes = sorted({k.rsplit(".", 1)[0] for k in state.keys()})
        shard_merged = 0
        for prefix in prefixes:
            a_key = f"{prefix}.lora_A"
            b_key = f"{prefix}.lora_B"
            if a_key not in state or b_key not in state:
                continue
            layer_idx, subpath = prefix.split(".", 1)
            target_name = f"model.language_model.layers.{layer_idx}.{subpath}"
            if target_name not in named_modules:
                raise KeyError(f"Target module not found in base model: {target_name}")

            target_linear = named_modules[target_name]
            lora_a = state[a_key].to(torch.float32)
            lora_b = state[b_key].to(torch.float32)
            delta = (lora_b @ lora_a) * scaling

            with torch.no_grad():
                updated = target_linear.weight.detach().to("cpu", dtype=torch.float32) + delta
                target_linear.weight.copy_(updated.to(target_linear.weight.dtype).to(target_linear.weight.device))
            shard_merged += 1
        print(f"  Merged {shard_merged} LoRA layers from {path.name} (scaling={scaling})")
        merged_count += shard_merged

    return merged_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge 3-node LoRA shards and run Gemma 4 tool-calling inference.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--adapters", nargs="+", type=Path, required=True)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--prompt", default="How much free RAM and disk space does this computer have right now?")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device} | Loading base model from {args.model_path}...")

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_path)
    gen_config = GenerationConfig.from_pretrained(args.model_path)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",  # Avoids MPS sdpa quirk on Gemma 4
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    print(f"Base model loaded in {time.perf_counter() - t0:.1f}s")

    print("\n=== Merging Distributed LoRA Shards ===")
    t1 = time.perf_counter()
    total_merged = merge_lora_shards(model, args.adapters, args.lora_r, args.lora_alpha)
    print(f"Total merged: {total_merged} Linear layers in {time.perf_counter() - t1:.2f}s")

    messages = [
        {"role": "system", "content": "You are a concise local assistant with access to tools that run on this Windows machine."},
        {"role": "user", "content": args.prompt},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tools=DEFAULT_TOOLS,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(device)
    input_len = inputs["input_ids"].shape[-1]

    print(f"\n=== Generating With Merged LoRA Adapters ===")
    t2 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            eos_token_id=gen_config.eos_token_id,
            pad_token_id=gen_config.pad_token_id,
        )
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t2
    new_tokens = outputs[0][input_len:]
    decoded = processor.decode(new_tokens, skip_special_tokens=False)
    print(f"Output ({len(new_tokens)} tok in {elapsed:.2f}s, {len(new_tokens)/elapsed:.2f} tok/s):")
    print(decoded)


if __name__ == "__main__":
    main()
