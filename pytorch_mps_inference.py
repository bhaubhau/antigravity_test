"""
PyTorch + Transformers Inference on Apple Silicon (Metal / MPS)
===============================================================

Runs the local `gemma-4-e2b-it` checkpoint on the Mac mini M2's unified
memory using PyTorch's MPS (Metal Performance Shaders) backend.

Usage:
  python pytorch_mps_inference.py
  python pytorch_mps_inference.py --prompt "Explain unified memory in 2 sentences."
  python pytorch_mps_inference.py --text-only --max-new-tokens 128
  python pytorch_mps_inference.py --think --max-new-tokens 256
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    GenerationConfig,
    TextStreamer,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

DEFAULT_MODEL_PATH = Path.home() / "Documents/git/downloaded_models/gemma-4-e2b-it"


def pick_device() -> tuple[str, torch.dtype]:
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.bfloat16


def mps_mem_gib() -> str:
    if not torch.backends.mps.is_available():
        return "n/a"
    alloc = torch.mps.current_allocated_memory() / (1024**3)
    driver = torch.mps.driver_allocated_memory() / (1024**3)
    return f"allocated={alloc:.2f} GiB, driver={driver:.2f} GiB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 PyTorch/MPS inference on Apple Silicon.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--system", default="You are a concise, helpful assistant.")
    parser.add_argument("--prompt", default="Explain Apple Silicon unified memory for local AI in 2 short sentences.")
    parser.add_argument("--text-only", action="store_true", help="Load Gemma4ForCausalLM (skips vision/audio encoders).")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--attn", default="eager", choices=("eager", "sdpa"), help="Attention backend (`eager` avoids MPS sdpa quirks on Gemma 4).")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device, dtype = pick_device()
    print(f"PyTorch {torch.__version__} | device={device} | dtype={dtype}")
    print(f"Model path: {args.model_path}")

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_path)
    gen_config = GenerationConfig.from_pretrained(args.model_path)

    model_cls = AutoModelForMultimodalLM
    if args.text_only:
        print("Note: checkpoint uses `model.language_model.*` keys, so loading via AutoModelForMultimodalLM (100% key match).")
    model = model_cls.from_pretrained(
        args.model_path,
        dtype=dtype,
        attn_implementation=args.attn,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    print(f"Loaded ({model_cls.__name__}) in {time.perf_counter() - t0:.1f}s | MPS mem: {mps_mem_gib()}")

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=args.think,
    )
    # Keep `mm_token_type_ids` when using AutoModelForMultimodalLM.
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "eos_token_id": gen_config.eos_token_id,
        "pad_token_id": gen_config.pad_token_id,
    }
    if args.greedy:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs.update(
            do_sample=True,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

    tokenizer = getattr(processor, "tokenizer", processor)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    print(f"\n=== Generating (prompt={input_len} tokens, max_new_tokens={args.max_new_tokens}, eos={gen_config.eos_token_id}) ===")
    t1 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, streamer=streamer, **gen_kwargs)
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t1

    new_tokens = outputs[0][input_len:]
    tok_s = len(new_tokens) / elapsed if elapsed > 0 else 0.0
    print(f"\nGenerated {len(new_tokens)} tokens in {elapsed:.2f}s ({tok_s:.2f} tok/s) | MPS mem: {mps_mem_gib()}")


if __name__ == "__main__":
    main()
