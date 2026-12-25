"""
Low-Memory Quantized Local Inference — Gemma 4 E2B IT
=====================================================

Why this script exists:
  The unquantized `gemma-4-e2b-it` checkpoint (`model.safetensors`) is
  9.54 GiB in bfloat16. On a 16 GB laptop with ~3–4 GB of free RAM, loading
  it directly with `AutoModelForMultimodalLM.from_pretrained(...)` causes
  heavy disk swapping or crashes.

Inspecting `model.safetensors` reveals where those 9.54 GiB actually go:
  - Per-layer embeddings (`embed_tokens_per_layer`) : 4.38 GiB (45.8%)
  - Text transformer backbone (276 Linear layers)   : 3.50 GiB (36.6%)
  - Main token embeddings (`embed_tokens`/lm_head)  : 0.75 GiB  (7.9%)
  - Audio encoder (unused for text-only)            : 0.57 GiB  (6.0%)
  - Vision encoder (unused for text-only)           : 0.31 GiB  (3.3%)

How this script slashes active RAM from 9.54 GiB down to ~1.7 GiB:
  1. Skip vision & audio encoders by using `Gemma4ForCausalLM` (-0.89 GiB).
  2. Build the model skeleton on the `meta` device (0 bytes allocated).
  3. Memory-map `embed_tokens_per_layer` directly from disk via `safetensors`
     so only the exact token rows needed for your prompt/reply are read
     (-4.38 GiB upfront RAM).
  4. Stream the 276 Linear layers one at a time directly into **INT4**
     (or INT8) weight-only quantized tensors with per-row symmetric scales
     (-2.60 GiB in INT4, -1.75 GiB in INT8). RAM never spikes to 9.54 GiB!

Usage:
  python quantized_inference.py
  python quantized_inference.py --bits 4 --max-new-tokens 40 --prompt "What is quantization in one sentence?"
  python quantized_inference.py --bits 8 --greedy --max-new-tokens 40
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import struct
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoProcessor, GenerationConfig, TextStreamer
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4ForCausalLM,
    Gemma4TextRotaryEmbedding,
)

DEFAULT_MODEL_PATH = Path.home() / "downloaded_models" / "gemma-4-e2b-it"


def rss_gib() -> float:
    """Return this Python process's current physical RAM usage (RSS) in GiB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


def free_ram_gib() -> float:
    """Return currently available system RAM in GiB."""
    return psutil.virtual_memory().available / (1024**3)


class DirectSafetensorsReader:
    """
    Minimal direct-I/O reader for `.safetensors` files.

    Why use `seek()` + `read()` instead of `safetensors.safe_open` (mmap)?
      `safe_open` memory-maps the entire 9.54 GiB file into the process's
      address space. As you stream-load layers, Windows adds those mapped
      file pages to the process working set (RSS), making RAM look like
      ~5.3 GiB even after quantizing to 0.88 GiB. Plain `seek()` + `read()`
      reads only the bytes of the single tensor/row requested with zero
      persistent mmap footprint.

    Safetensors binary format (only 3 parts!):
      [8-byte uint64 header_len][UTF-8 JSON header][raw tensor bytes]
    """

    def __init__(self, path: Path):
        self.path = path
        self._fp = open(path, "rb")
        (header_len,) = struct.unpack("<Q", self._fp.read(8))
        self.header = json.loads(self._fp.read(header_len).decode("utf-8"))
        self.data_start = 8 + header_len

    def keys(self) -> set[str]:
        return {k for k in self.header.keys() if k != "__metadata__"}

    def _torch_dtype(self, st_dtype: str) -> torch.dtype:
        mapping = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "I8": torch.int8,
            "U8": torch.uint8,
        }
        if st_dtype not in mapping:
            raise ValueError(f"Unsupported safetensors dtype: {st_dtype}")
        return mapping[st_dtype]

    def get_tensor(self, name: str) -> torch.Tensor:
        meta = self.header[name]
        start, end = meta["data_offsets"]
        self._fp.seek(self.data_start + start)
        raw = bytearray(self._fp.read(end - start))
        dtype = self._torch_dtype(meta["dtype"])
        return torch.frombuffer(raw, dtype=dtype).reshape(meta["shape"]).clone()

    def get_row(self, name: str, row_idx: int) -> torch.Tensor:
        meta = self.header[name]
        start, _ = meta["data_offsets"]
        shape = meta["shape"]
        dtype = self._torch_dtype(meta["dtype"])
        elem_size = torch.tensor([], dtype=dtype).element_size()
        row_bytes = shape[1] * elem_size
        self._fp.seek(self.data_start + start + row_idx * row_bytes)
        raw = bytearray(self._fp.read(row_bytes))
        return torch.frombuffer(raw, dtype=dtype).reshape(1, shape[1]).clone()

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()


class DiskBackedScaledEmbedding(nn.Module):
    """
    Drop-in replacement for `Gemma4TextScaledWordEmbedding` that keeps the
    huge 4.38 GiB `embed_tokens_per_layer` table on disk instead of loading
    all 262,144 rows into RAM.

    For each forward call, it seeks directly to the byte offset of each
    token's row, reads only those bytes (~17.9 KiB per token), and caches
    hot rows in a small in-memory dict.
    """

    def __init__(self, reader: DirectSafetensorsReader, tensor_name: str, embed_scale: float, dtype: torch.dtype):
        super().__init__()
        self._reader = reader
        self._tensor_name = tensor_name
        self.embed_scale = float(embed_scale)
        self.target_dtype = dtype
        self._cache: dict[int, torch.Tensor] = {}

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.detach().reshape(-1).tolist()
        rows = []
        for tid in flat_ids:
            row = self._cache.get(tid)
            if row is None:
                row = self._reader.get_row(self._tensor_name, tid).to(dtype=self.target_dtype) * self.embed_scale
                if len(self._cache) < 2048:
                    self._cache[tid] = row
            rows.append(row)
        out = torch.cat(rows, dim=0).reshape(*input_ids.shape, -1)
        return out.to(device=input_ids.device, dtype=self.target_dtype)


class WeightOnlyQuantLinear(nn.Module):
    """
    Educational weight-only symmetric per-row quantized Linear layer.

    How quantization shrinks memory:
      - A BF16 weight uses 16 bits per number.
      - INT8 uses 8 bits per number (2x smaller):
            q = round(w / scale),  where scale = max(|row|) / 127
      - INT4 uses 4 bits per number (4x smaller):
            q = round(w / scale),  where scale = max(|row|) / 7
        Two signed 4-bit integers (shifted by +8 into 0..15) are packed into
        a single `uint8` byte: low nibble = even col, high nibble = odd col.

    During `forward(x)`, ONLY this single layer's weight matrix is unpacked
    and dequantized back to floating point right before `F.linear(x, w)`,
    then immediately discarded — trading a tiny bit of CPU math for a huge
    RAM reduction.
    """

    def __init__(self, weight: torch.Tensor, bits: int = 4, bias: torch.Tensor | None = None):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.bits = bits
        self.out_features, self.in_features = weight.shape

        w_fp32 = weight.detach().to(torch.float32)

        if bits == 8:
            # Per-output-channel (per-row) symmetric absmax quantization.
            scale = w_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(w_fp32 / scale), -127, 127).to(torch.int8)
            self.register_buffer("qweight", q)
            # Store 1D scale so we can multiply the tiny output vector AFTER matmul!
            self.register_buffer("scale", scale.squeeze(1).to(torch.float32))
            self._odd_in = False
        else:
            # INT4: range [-7, 7], packed 2 values per uint8 byte.
            scale = w_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
            q = torch.clamp(torch.round(w_fp32 / scale), -7, 7).to(torch.int16) + 8  # [1..15]
            self._odd_in = (self.in_features % 2 == 1)
            if self._odd_in:
                q = F.pad(q, (0, 1), value=8)
            packed = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8).contiguous()
            self.register_buffer("qweight", packed)
            self.register_buffer("scale", scale.squeeze(1).to(torch.float32))

        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32))
        else:
            self.bias = None

    def _unpack_fp32(self) -> torch.Tensor:
        if self.bits == 8:
            return self.qweight.to(torch.float32)
        # Unpack low nibble (even columns) and high nibble (odd columns).
        lo = (self.qweight & 0x0F).to(torch.int8) - 8
        hi = (self.qweight >> 4).to(torch.int8) - 8
        unpacked = torch.stack((lo, hi), dim=-1).reshape(self.out_features, -1)
        if self._odd_in:
            unpacked = unpacked[:, : self.in_features]
        return unpacked.to(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Optimization: x @ (W_int * s)^T == (x @ W_int^T) * s
        # Multiplying the tiny output vector by `scale` avoids scaling the entire
        # weight matrix (1,536x fewer multiplications per layer on a single token!).
        w_fp32 = self._unpack_fp32()
        out = F.linear(x.to(torch.float32), w_fp32) * self.scale
        if self.bias is not None:
            out = out + self.bias
        return out.to(x.dtype)


def _set_module_by_name(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _set_param_or_buffer(root: nn.Module, dotted_name: str, tensor: torch.Tensor, is_buffer: bool) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    leaf = parts[-1]
    if is_buffer:
        parent.register_buffer(leaf, tensor, persistent=False)
    else:
        setattr(parent, leaf, nn.Parameter(tensor, requires_grad=False))


class QuantizedLoRALinear(nn.Module):
    """Wraps a quantized base Linear with separately quantized LoRA A/B adapters."""

    def __init__(
        self,
        base: WeightOnlyQuantLinear,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        bits: int = 4,
    ):
        super().__init__()
        self.base = base
        self.scaling = float(scaling)
        self.q_lora_a = WeightOnlyQuantLinear(lora_a, bits=bits, bias=None)
        self.q_lora_b = WeightOnlyQuantLinear(lora_b, bits=bits, bias=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.q_lora_b(self.q_lora_a(x)) * self.scaling
        return (base_out.to(torch.float32) + delta.to(torch.float32)).to(x.dtype)


def _load_lora_adapter(adapter_path: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    """Load LoRA `(lora_A, lora_B)` pairs from a `.pt` adapter file."""
    raw = torch.load(adapter_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        scaling = float(raw.get("scaling", 2.0))
        sd = raw["state_dict"]
    else:
        scaling = 2.0
        sd = raw

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in sd.items():
        if k.endswith(".lora_A"):
            prefix = k[: -len(".lora_A")]
            # Normalize `model.language_model.layers.X...` -> `model.layers.X...`
            norm = prefix.replace("model.language_model.", "model.", 1)
            b_key = prefix + ".lora_B"
            if b_key in sd:
                pairs[norm] = (v.detach().to(torch.float32), sd[b_key].detach().to(torch.float32))
    return pairs, scaling


def load_quantized_gemma4(
    model_path: Path,
    bits: int = 4,
    lora_adapter: Path | None = None,
    lora_mode: str = "attach",
    adapter_bits: int = 4,
) -> tuple[Gemma4ForCausalLM, object]:
    """
    Build `Gemma4ForCausalLM` on `meta` device and stream-load weights directly
    from `model.safetensors` with INT4/INT8 quantization + mmap'd PLE table.
    """
    safetensors_path = model_path / "model.safetensors"
    config = AutoConfig.from_pretrained(model_path)
    text_cfg = config.text_config

    print(f"Starting RSS      : {rss_gib():.2f} GiB | System free RAM: {free_ram_gib():.2f} GiB")
    t0 = time.perf_counter()

    # 1. Create the empty architecture skeleton on `meta` (uses ~0 bytes of RAM).
    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)

    # Open with direct seek/read so the 9.54 GiB file is NOT memory-mapped into RSS.
    st_file = DirectSafetensorsReader(safetensors_path)
    st_keys = st_file.keys()

    # 2. Replace `embed_tokens_per_layer` with the disk-backed embedding.
    ple_scale = model.model.embed_tokens_per_layer.scalar_embed_scale
    model.model.embed_tokens_per_layer = DiskBackedScaledEmbedding(
        reader=st_file,
        tensor_name="model.language_model.embed_tokens_per_layer.weight",
        embed_scale=ple_scale,
        dtype=torch.bfloat16,
    )

    # 3. Reinitialize rotary embedding buffers directly on CPU.
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(text_cfg)

    # 4. Stream-load `embed_tokens` in float32? Wait: BF16 keeps it at 0.75 GiB (half of fp32!).
    #    Keep `embed_tokens` in bfloat16 and tie `lm_head.weight` directly to it.
    embed_w = st_file.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16)
    embed_scale = model.model.embed_tokens.scalar_embed_scale
    model.model.embed_tokens.weight = nn.Parameter(embed_w, requires_grad=False)
    model.model.embed_tokens.register_buffer(
        "embed_scale", torch.tensor(embed_scale, dtype=torch.bfloat16), persistent=False
    )
    model.lm_head.weight = model.model.embed_tokens.weight

    # 5. Quantize every `nn.Linear` inside the text backbone (excluding tied `lm_head`)
    #    one tensor at a time directly from disk.
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    lora_scaling = 2.0
    if lora_adapter is not None:
        lora_pairs, lora_scaling = _load_lora_adapter(lora_adapter)
        print(
            f"LoRA adapter      : {lora_adapter.name} ({len(lora_pairs)} layers, "
            f"scaling={lora_scaling}, mode={lora_mode}, adapter_bits=INT{adapter_bits})"
        )

    linear_names = [
        name for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name != "lm_head"
    ]
    bf16_bytes = 0
    quant_bytes = 0
    adapter_fp32_bytes = 0
    adapter_quant_bytes = 0
    attached_count = 0
    for name in linear_names:
        st_key = name.replace("model.", "model.language_model.", 1) + ".weight"
        w = st_file.get_tensor(st_key)
        bf16_bytes += w.numel() * 2
        lora_ab = lora_pairs.get(name)
        if lora_ab is not None and lora_mode == "merge":
            a, b = lora_ab
            w = w.to(torch.float32) + lora_scaling * (b @ a)
            attached_count += 1
        q_mod = WeightOnlyQuantLinear(w, bits=bits, bias=None)
        quant_bytes += q_mod.qweight.numel() * q_mod.qweight.element_size()
        quant_bytes += q_mod.scale.numel() * q_mod.scale.element_size()
        del w
        if lora_ab is not None and lora_mode == "attach":
            a, b = lora_ab
            adapter_fp32_bytes += (a.numel() + b.numel()) * 4
            wrapped = QuantizedLoRALinear(q_mod, a, b, scaling=lora_scaling, bits=adapter_bits)
            adapter_quant_bytes += (
                wrapped.q_lora_a.qweight.numel() * wrapped.q_lora_a.qweight.element_size()
                + wrapped.q_lora_a.scale.numel() * wrapped.q_lora_a.scale.element_size()
                + wrapped.q_lora_b.qweight.numel() * wrapped.q_lora_b.qweight.element_size()
                + wrapped.q_lora_b.scale.numel() * wrapped.q_lora_b.scale.element_size()
            )
            _set_module_by_name(model, name, wrapped)
            attached_count += 1
        else:
            _set_module_by_name(model, name, q_mod)

    # 6. Load remaining tiny parameters/buffers (RMSNorm weights & layer_scalar).
    for name, _ in list(model.named_parameters()):
        if name.endswith(("qweight", "scale")) or name.startswith(("model.embed_tokens.", "lm_head.")):
            continue
        st_key = name.replace("model.", "model.language_model.", 1)
        if st_key in st_keys:
            _set_param_or_buffer(model, name, st_file.get_tensor(st_key).to(torch.bfloat16), is_buffer=False)

    for name, _ in list(model.named_buffers()):
        if "layer_scalar" in name:
            st_key = name.replace("model.", "model.language_model.", 1)
            if st_key in st_keys:
                _set_param_or_buffer(model, name, st_file.get_tensor(st_key).to(torch.bfloat16), is_buffer=True)

    # Sanity check: ensure nothing was left on the `meta` device.
    meta_left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unloaded meta tensors remain: {meta_left[:10]}")

    model.eval()
    gc.collect()
    elapsed = time.perf_counter() - t0

    print(f"Loaded in         : {elapsed:.1f}s")
    print(f"Quantized layers  : {len(linear_names)} Linear layers -> INT{bits}")
    print(f"Backbone size     : {bf16_bytes / 1024**3:.2f} GiB (BF16) -> {quant_bytes / 1024**3:.2f} GiB (INT{bits})")
    if lora_adapter is not None:
        if lora_mode == "attach":
            print(
                f"LoRA adapters     : {attached_count}/{len(lora_pairs)} attached | "
                f"{adapter_fp32_bytes / 1024**2:.2f} MiB (FP32) -> {adapter_quant_bytes / 1024**2:.2f} MiB (INT{adapter_bits})"
            )
        else:
            print(f"LoRA adapters     : {attached_count}/{len(lora_pairs)} merged before INT{bits} quantization")
    print(f"PLE lookup table  : 4.38 GiB kept on disk (direct seek/read row-by-row)")
    print(f"Process RAM (RSS) : {rss_gib():.2f} GiB | System free RAM: {free_ram_gib():.2f} GiB")

    return model, st_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-memory INT4/INT8 quantized Gemma 4 inference.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4, help="Quantization bit-width for Linear layers.")
    parser.add_argument("--system", default="You are a concise, helpful assistant.")
    parser.add_argument("--prompt", default="Explain quantization for local AI models in 2 short sentences.")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true", help="Use deterministic greedy decoding.")
    parser.add_argument("--think", action="store_true", help="Enable Gemma 4 thinking mode.")
    parser.add_argument("--lora-adapter", type=Path, default=None, help="Optional `.pt` LoRA adapter file to load.")
    parser.add_argument("--lora-mode", choices=("attach", "merge"), default="attach", help="attach=quantize LoRA A/B separately, merge=fuse before quantizing base.")
    parser.add_argument("--adapter-bits", type=int, choices=(4, 8), default=4, help="Quantization bit-width for LoRA adapters in attach mode.")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    print(f"=== Loading {args.model_path.name} (INT{args.bits} + disk-backed PLE) ===")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model, _st_handle = load_quantized_gemma4(
        args.model_path,
        bits=args.bits,
        lora_adapter=args.lora_adapter,
        lora_mode=args.lora_mode,
        adapter_bits=args.adapter_bits,
    )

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
    # `Gemma4ForCausalLM` is text-only and does not accept multimodal token type IDs.
    inputs.pop("mm_token_type_ids", None)
    input_len = inputs["input_ids"].shape[-1]

    # Load the model's `generation_config.json` so `generate()` knows all stop tokens!
    # Important catch for Gemma 4: `text_config.eos_token_id` is only `1`, while
    # `<turn|>` is token `106` (listed in `generation_config.json`: `[1, 106, 50]`).
    # Without this, generation won't stop at `<turn|>` and keeps running to max_new_tokens.
    gen_config = GenerationConfig.from_pretrained(args.model_path)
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
    elapsed = time.perf_counter() - t1

    new_tokens = outputs[0][input_len:]
    tok_s = len(new_tokens) / elapsed if elapsed > 0 else 0.0
    stopped_on_eos = int(new_tokens[-1]) in (
        gen_config.eos_token_id if isinstance(gen_config.eos_token_id, list) else [gen_config.eos_token_id]
    )

    print(f"\nGenerated {len(new_tokens)} tokens in {elapsed:.1f}s ({tok_s:.2f} tok/s) | stopped_on_eos={stopped_on_eos}")
    print(f"Peak/current RSS  : {rss_gib():.2f} GiB | System free RAM: {free_ram_gib():.2f} GiB")

    raw_response = processor.decode(new_tokens, skip_special_tokens=False)
    _st_handle.close()
    if hasattr(processor, "parse_response") and args.think:
        print("\n=== Parsed (with thinking) ===")
        print(processor.parse_response(raw_response, prefix=inputs["input_ids"]))


if __name__ == "__main__":
    main()
