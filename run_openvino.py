"""
Fast Fused OpenVINO GenAI Inference — Gemma 4 E2B IT (Windows / Linux CPU)
==========================================================================

Loads a pre-built OpenVINO IR directory (INT4 or INT8) created by
`build_openvino.py` and runs fused SIMD/AVX2 generation directly from Python.

Supports dynamic LoRA adapter attach/enable/disable via `AdapterConfig`
(for `.safetensors` LoRA adapters supported by OpenVINO GenAI) — pass
`--adapter path/to/adapter.safetensors --adapter-alpha 1.0`.

Usage:
  python run_openvino.py --model-dir C:\\Users\\...\\downloaded_models\\gemma-4-e2b-it-int4-ov
  python run_openvino.py --model-dir <ov_dir> --prompt "Explain quantization in 2 sentences." --max-new-tokens 64
  python run_openvino.py --model-dir <ov_dir> --prompt-file prompt.txt --max-new-tokens 256
  python run_openvino.py --model-dir <ov_dir> --adapter my_lora.safetensors --adapter-alpha 1.0
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import openvino_genai as ov_genai
import psutil

DEFAULT_OV_DIR = Path.home() / "downloaded_models" / "gemma-4-e2b-it-int4-ov"


def rss_gib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast OpenVINO GenAI inference for Gemma 4.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OV_DIR)
    parser.add_argument("--device", default="CPU", help="OpenVINO device (CPU, GPU, NPU, AUTO).")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", default=None, help="Inline prompt text.")
    prompt_group.add_argument("--prompt-file", type=Path, default=None, help="Path to a UTF-8 text file containing the prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy decoding.")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional dynamic LoRA adapter (.safetensors).")
    parser.add_argument("--adapter-alpha", type=float, default=1.0, help="Adapter scaling strength (0.0 disables).")
    args = parser.parse_args()

    if args.prompt_file is not None:
        if not args.prompt_file.exists():
            raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")
        prompt_text = args.prompt_file.read_text(encoding="utf-8").strip()
        if not prompt_text:
            raise ValueError(f"Prompt file is empty: {args.prompt_file}")
    elif args.prompt is not None:
        prompt_text = args.prompt
    else:
        prompt_text = "Explain quantization for local AI models in 2 short sentences."

    if not args.model_dir.exists():
        raise FileNotFoundError(
            f"OpenVINO IR directory not found: {args.model_dir}\n"
            "Run `python build_openvino.py --download-official` or export your local model first."
        )

    print(f"=== Loading OpenVINO IR: {args.model_dir.name} on {args.device} ===")
    print(f"Starting RSS      : {rss_gib():.2f} GiB")
    t0 = time.perf_counter()

    pipe_kwargs: dict = {}
    adapter_cfg = None
    if args.adapter is not None:
        adapter = ov_genai.Adapter(str(args.adapter))
        adapter_cfg = ov_genai.AdapterConfig(adapter, args.adapter_alpha)
        pipe_kwargs["adapters"] = adapter_cfg

    pipe = ov_genai.VLMPipeline(str(args.model_dir), args.device, **pipe_kwargs)
    load_s = time.perf_counter() - t0
    print(f"Loaded in         : {load_s:.2f}s | RSS: {rss_gib():.2f} GiB")

    gen_cfg = ov_genai.GenerationConfig()
    gen_cfg.max_new_tokens = args.max_new_tokens
    gen_cfg.apply_chat_template = False
    if args.temperature <= 0.0:
        gen_cfg.do_sample = False
    else:
        gen_cfg.do_sample = True
        gen_cfg.temperature = args.temperature

    if adapter_cfg is not None:
        gen_cfg.adapters = adapter_cfg

    # Pre-format using Gemma 4's native turn markers so OpenVINO's Jinja parser
    # doesn't choke on multiline string literals inside `chat_template.jinja`.
    formatted_prompt = f"<|turn>user\n{prompt_text}<turn|>\n<|turn>model\n"

    # Stream tokens live and count exact generated tokens via callback.
    token_count = 0

    def streamer(subword: str) -> bool:
        nonlocal token_count
        token_count += 1
        print(subword, end="", flush=True)
        return False

    print(f"\n=== Generating (max_new_tokens={args.max_new_tokens}, temp={args.temperature}) ===")
    t1 = time.perf_counter()
    result = pipe.generate(formatted_prompt, generation_config=gen_cfg, streamer=streamer)
    elapsed = time.perf_counter() - t1

    # Prefer OpenVINO's own perf_metrics if available for exact decode tok/s.
    print()
    pm = getattr(result, "perf_metrics", None)
    if pm is not None:
        try:
            gen_tok_s = pm.get_throughput().mean
            ttft_ms = pm.get_ttft().mean
            print(f"\nOpenVINO stats    : {gen_tok_s:.2f} tok/s | TTFT={ttft_ms:.1f} ms | wall={elapsed:.2f}s")
        except Exception:
            print(f"\nGenerated         : ~{token_count} chunks in {elapsed:.2f}s ({token_count/elapsed:.2f} chunks/s)")
    else:
        tok_s = token_count / elapsed if elapsed > 0 else 0.0
        print(f"\nGenerated         : ~{token_count} chunks in {elapsed:.2f}s ({tok_s:.2f} chunks/s)")
    print(f"Peak/current RSS  : {rss_gib():.2f} GiB")


if __name__ == "__main__":
    main()
