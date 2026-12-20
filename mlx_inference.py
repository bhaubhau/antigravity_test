"""
Native MLX Inference on Apple Silicon (Metal)
=============================================

Runs the local `gemma-4-e2b-it` checkpoint using Apple's native MLX framework
(`mlx` + `mlx-lm`), designed specifically for Apple Silicon unified memory
and Metal GPU kernels.

Compared to PyTorch/MPS:
  - Lazy evaluation graph + Metal-fused kernels for fast token generation
  - Built-in GPU 4-bit/8-bit quantization kernels (`--quantize-bits 4`)
  - Minimal Python overhead and lower peak memory

Usage:
  python mlx_inference.py
  python mlx_inference.py --quantize-bits 4 --prompt "Compare MLX and PyTorch in 2 sentences."
  python mlx_inference.py --max-tokens 128 --temp 0.0   # temp=0.0 is greedy decoding
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

DEFAULT_MODEL_PATH = Path.home() / "Documents/git/downloaded_models/gemma-4-e2b-it"


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 native MLX inference on Apple Silicon.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--system", default="You are a concise, helpful assistant.")
    parser.add_argument("--prompt", default="Explain Apple Silicon unified memory for local AI in 2 short sentences.")
    parser.add_argument("--quantize-bits", type=int, choices=(0, 4, 8), default=0, help="0=original BF16, 4 or 8=quantize on load.")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temp", type=float, default=0.0, help="0.0 = greedy deterministic decoding.")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    print(f"MLX {mx.__version__} | device={mx.default_device()}")
    print(f"Model path: {args.model_path}")

    t0 = time.perf_counter()
    model, tokenizer = load(str(args.model_path))
    if args.quantize_bits in (4, 8):
        print(f"Quantizing linear layers to INT{args.quantize_bits} (group_size={args.group_size}) on Metal...")
        nn.quantize(model, bits=args.quantize_bits, group_size=args.group_size)
        mx.eval(model.parameters())
    print(f"Loaded in {time.perf_counter() - t0:.2f}s | Active mem: {mx.get_active_memory() / 1024**3:.2f} GiB")

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    sampler = make_sampler(temp=args.temp, top_p=args.top_p, top_k=args.top_k)

    print(f"\n=== Generating (max_tokens={args.max_tokens}, temp={args.temp}) ===")
    last_response = None
    for response in stream_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=args.max_tokens,
        sampler=sampler,
    ):
        print(response.text, end="", flush=True)
        last_response = response
    print()

    if last_response is not None:
        print(
            f"\nPrompt: {last_response.prompt_tokens} tokens ({last_response.prompt_tps:.1f} tok/s) | "
            f"Generation: {last_response.generation_tokens} tokens ({last_response.generation_tps:.2f} tok/s) | "
            f"Peak mem: {last_response.peak_memory:.2f} GiB"
        )


if __name__ == "__main__":
    main()
