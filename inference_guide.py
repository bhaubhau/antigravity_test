"""
Local LLM Inference Guide — Gemma 4 E2B IT
==========================================

This script walks through every step of running a local instruction-tuned
Hugging Face model using PyTorch + Transformers.

Two modes:
  1. Dry-run (default, very low RAM):
       python inference_guide.py
     Loads only the lightweight processor/tokenizer and prints the exact
     chat-formatted prompt, token IDs, and decoded pieces so you can see
     what actually goes into the model.

  2. Full inference (loads the ~9.54 GiB bfloat16 weights into RAM/VRAM):
       python inference_guide.py --run
       python inference_guide.py --run --prompt "Explain recursion simply." --max-new-tokens 128
       python inference_guide.py --run --think   # Enable Gemma 4 reasoning mode
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoProcessor

# Path to your local model directory (no internet download needed!).
DEFAULT_MODEL_PATH = Path.home() / "downloaded_models" / "gemma-4-e2b-it"


def pick_device_and_dtype() -> tuple[str, torch.dtype]:
    """
    Choose where to run the model and in what numerical precision.

    - NVIDIA GPU (CUDA): fast, supports bfloat16/float16 natively.
    - Apple Silicon (MPS): GPU-accelerated on Macs.
    - CPU: works anywhere, slower. Note: model.safetensors is stored in
      bfloat16 (~9.54 GiB). Converting to float32 on CPU would DOUBLE RAM
      usage to ~19 GiB, so we keep bfloat16 (or let `dtype="auto"` keep it).
    """
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.bfloat16


def inspect_model_config(model_path: Path) -> None:
    """Read config.json (tiny file) without loading the huge weights."""
    config = AutoConfig.from_pretrained(model_path)
    text_cfg = getattr(config, "text_config", config)
    weights_file = model_path / "model.safetensors"
    weights_gib = weights_file.stat().st_size / (1024**3) if weights_file.exists() else 0.0

    print("\n=== Step 1: Model Metadata (from config.json) ===")
    print(f"Model path        : {model_path}")
    print(f"Architecture      : {config.architectures}")
    print(f"Weights file size : {weights_gib:.2f} GiB (stored as {getattr(config, 'dtype', 'unknown')})")
    print(f"Text layers       : {getattr(text_cfg, 'num_hidden_layers', '?')}")
    print(f"Hidden size       : {getattr(text_cfg, 'hidden_size', '?')}")
    print(f"Vocab size        : {getattr(text_cfg, 'vocab_size', '?'):,}")
    print(f"Max context       : {getattr(text_cfg, 'max_position_embeddings', '?'):,} tokens")


def prepare_inputs(
    processor,
    system_prompt: str,
    user_prompt: str,
    enable_thinking: bool,
):
    """
    Step 2 & 3: Format chat messages with the model's chat template and tokenize.

    Why a chat template?
      Base models just continue raw text. Instruction-tuned ('-it') models were
      trained on conversations wrapped with special role tokens (system / user /
      assistant / turn-end tokens). `apply_chat_template` applies the exact
      template saved in `chat_template.jinja` inside the model folder.

    What is tokenization?
      Neural networks only operate on numbers, not strings. The tokenizer splits
      text into subword pieces called tokens and maps each piece to an integer ID.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # First render as plain text (without tokenizing) just so we can inspect it.
    rendered_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # Appends the start of the assistant's turn
        enable_thinking=enable_thinking,
    )

    print("\n=== Step 2: Chat Template Output (what the model actually reads) ===")
    print(rendered_text)

    # Now tokenize into PyTorch tensors (`return_tensors="pt"`).
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )

    input_ids = inputs["input_ids"][0]
    tokenizer = getattr(processor, "tokenizer", processor)
    print("\n=== Step 3: Tokenization ===")
    print(f"Tensor shape      : {tuple(inputs['input_ids'].shape)}  (batch_size, sequence_length)")
    print(f"Token count       : {len(input_ids)} tokens")
    print(f"First 20 token IDs: {input_ids[:20].tolist()}")
    print("Decoded tokens    :", [tokenizer.decode([tid]) for tid in input_ids[:20]])

    return inputs


def run_generation(
    model_path: Path,
    processor,
    inputs,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    greedy: bool,
) -> None:
    """
    Step 4–6: Load weights into memory, generate tokens, and decode the reply.
    """
    from transformers import AutoModelForMultimodalLM

    device, dtype = pick_device_and_dtype()
    print("\n=== Step 4: Loading Model Weights ===")
    print(f"Target device     : {device} | dtype: {dtype}")
    print("Tip: On CPU with ~16 GB total RAM, close heavy apps before running this.")

    t0 = time.perf_counter()
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        dtype=dtype,               # Keep bfloat16 weights to avoid doubling RAM usage
        device_map="auto" if device != "cpu" else None,
        low_cpu_mem_usage=True,    # Stream tensors into memory without extra copies
    )
    if device == "cpu":
        model.to("cpu")
    model.eval()  # Inference mode: disables training-only behavior like dropout
    print(f"Loaded in {time.perf_counter() - t0:.1f}s")

    # Move input tensors to the same device as the model.
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]

    # Generation settings control how the next token is picked at each step:
    # - Greedy (do_sample=False): always pick the single highest-probability token.
    #   Deterministic, great for factual answers / debugging.
    # - Sampling (do_sample=True): sample randomly from the probability distribution,
    #   shaped by:
    #     * temperature : lower (<1) = more focused, higher (>1) = more creative
    #     * top_k       : only consider the K most likely next tokens
    #     * top_p       : (nucleus sampling) only keep tokens covering top P prob mass
    gen_kwargs = {"max_new_tokens": max_new_tokens}
    if greedy:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs.update(
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    print("\n=== Step 5: Generating Tokens (autoregressive loop) ===")
    print(f"Parameters: {gen_kwargs}")
    t1 = time.perf_counter()

    # torch.inference_mode() turns off gradient tracking (huge memory + speed win).
    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    elapsed = time.perf_counter() - t1

    # `outputs[0]` contains [prompt tokens..., newly generated tokens...].
    # Slice from `input_len` onward so we decode ONLY the model's reply.
    new_tokens = outputs[0][input_len:]
    tok_per_sec = len(new_tokens) / elapsed if elapsed > 0 else 0.0

    print(f"Generated {len(new_tokens)} tokens in {elapsed:.1f}s ({tok_per_sec:.2f} tok/s)")

    print("\n=== Step 6: Decoding & Parsing Response ===")
    raw_response = processor.decode(new_tokens, skip_special_tokens=False)
    print("Raw decoded text (with special tokens):")
    print(raw_response)

    if hasattr(processor, "parse_response"):
        parsed = processor.parse_response(raw_response, prefix=inputs["input_ids"])
        print("\nParsed response:")
        print(parsed)
    else:
        print("\nClean decoded text:")
        print(processor.decode(new_tokens, skip_special_tokens=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Educational local inference script for Gemma 4.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--system", default="You are a concise, helpful assistant.")
    parser.add_argument("--prompt", default="Explain how a neural network generates one word at a time in 2 sentences.")
    parser.add_argument("--think", action="store_true", help="Enable Gemma 4 built-in thinking/reasoning mode.")
    parser.add_argument("--run", action="store_true", help="Actually load model weights and run generation.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true", help="Use deterministic greedy decoding (do_sample=False).")
    args = parser.parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_path}")

    # Optional: disable Hugging Face symlink/hub telemetry noise for pure offline runs.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    device, dtype = pick_device_and_dtype()
    print(f"PyTorch {torch.__version__} | Detected device: {device} | dtype: {dtype}")

    inspect_model_config(args.model_path)

    # AutoProcessor loads the tokenizer AND image/audio/video preprocessors together.
    processor = AutoProcessor.from_pretrained(args.model_path)
    inputs = prepare_inputs(
        processor=processor,
        system_prompt=args.system,
        user_prompt=args.prompt,
        enable_thinking=args.think,
    )

    if args.run:
        run_generation(
            model_path=args.model_path,
            processor=processor,
            inputs=inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            greedy=args.greedy,
        )
    else:
        print("\n=== Dry Run Complete ===")
        print("Skipped loading the 9.54 GiB weights to keep RAM usage low.")
        print("To run real inference, pass `--run` (close other heavy apps first if RAM is tight):")
        print(f'  python {Path(__file__).name} --run --max-new-tokens 64')


if __name__ == "__main__":
    main()
