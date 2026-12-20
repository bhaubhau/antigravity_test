"""
Distributed Pipeline Coordinator (Stage 0) — Gemma 4 E2B IT (Unquantized BF16)
==============================================================================

Runs on the Mac mini M2 (`mac-mini`):
  - Stage 0 (local, MPS/Metal): embeddings + PLE + Layers 0..14 + KV cache
  - Stage 1 (TCP -> Windows)  : Layers 15..22 (original BF16 on Ryzen 5 CPU)
  - Stage 2 (TCP -> AMD A8)   : Layers 23..34 (original BF16 on A8 CPU)
  - Final head (local, MPS)   : RMSNorm + tied lm_head + softcapping -> next token

Every single weight across all 3 machines is 100% ORIGINAL, UNQUANTIZED BF16!
And it logs exact per-stage compute latency, Wi-Fi transfer overhead, and
payload sizes so you can see exactly where time is spent in distributed inference.

Usage:
  python distributed_coordinator.py \
      --workers 192.168.0.132:50051:15:23 192.168.0.143:50052:23:35 \
      --max-new-tokens 48 --greedy \
      --prompt "Explain distributed inference across multiple computers in 2 short sentences."
"""

from __future__ import annotations

import argparse
import io
import json
import os
import socket
import struct
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoProcessor, GenerationConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
    Gemma4TextScaledWordEmbedding,
    KVSharingDict,
)

DEFAULT_MODEL_PATH = Path.home() / "Documents/git/downloaded_models/gemma-4-e2b-it"


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Worker closed connection.")
        buf.extend(chunk)
    return bytes(buf)


def send_msg(sock: socket.socket, obj: dict) -> int:
    bio = io.BytesIO()
    torch.save(obj, bio)
    payload = bio.getvalue()
    sock.sendall(struct.pack(">Q", len(payload)))
    sock.sendall(payload)
    return len(payload)


def recv_msg(sock: socket.socket) -> tuple[dict, int]:
    (length,) = struct.unpack(">Q", recv_exact(sock, 8))
    data = recv_exact(sock, length)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False), length


class DirectSafetensorsReader:
    def __init__(self, path: Path):
        self._fp = open(path, "rb")
        (header_len,) = struct.unpack("<Q", self._fp.read(8))
        self.header = json.loads(self._fp.read(header_len).decode("utf-8"))
        self.data_start = 8 + header_len

    def keys(self) -> set[str]:
        return {k for k in self.header if k != "__metadata__"}

    def get_tensor(self, name: str) -> torch.Tensor:
        meta = self.header[name]
        start, end = meta["data_offsets"]
        self._fp.seek(self.data_start + start)
        raw = bytearray(self._fp.read(end - start))
        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[meta["dtype"]]
        return torch.frombuffer(raw, dtype=dtype).reshape(meta["shape"]).clone()

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()


def set_tensor(root: nn.Module, name: str, tensor: torch.Tensor, is_buffer: bool = False) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    if is_buffer:
        parent.register_buffer(parts[-1], tensor, persistent=False)
    else:
        setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))


def load_stage0(model_path: Path, end_layer: int, device: str):
    config = AutoConfig.from_pretrained(model_path)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "eager"  # Avoid MPS sdpa bug on Gemma 4

    reader = DirectSafetensorsReader(model_path / "model.safetensors")
    st_keys = reader.keys()
    t0 = time.perf_counter()

    # Main embeddings (tied with lm_head)
    embed_scale = text_cfg.hidden_size**0.5
    embed_tokens = Gemma4TextScaledWordEmbedding(
        text_cfg.vocab_size, text_cfg.hidden_size, text_cfg.pad_token_id, embed_scale=embed_scale
    )
    embed_tokens.weight = nn.Parameter(
        reader.get_tensor("model.language_model.embed_tokens.weight"), requires_grad=False
    )
    embed_tokens.register_buffer("embed_scale", torch.tensor(embed_scale, dtype=torch.bfloat16), persistent=False)
    embed_tokens.to(device)

    # Tied lm_head
    lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)
    lm_head.weight = embed_tokens.weight

    # Per-layer embeddings (PLE) — fits easily in Mac mini's 16 GB unified memory!
    ple_dim = text_cfg.hidden_size_per_layer_input
    ple_scale = ple_dim**0.5
    embed_tokens_per_layer = Gemma4TextScaledWordEmbedding(
        text_cfg.vocab_size_per_layer_input,
        text_cfg.num_hidden_layers * ple_dim,
        text_cfg.pad_token_id,
        embed_scale=ple_scale,
    )
    embed_tokens_per_layer.weight = nn.Parameter(
        reader.get_tensor("model.language_model.embed_tokens_per_layer.weight"), requires_grad=False
    )
    embed_tokens_per_layer.register_buffer(
        "embed_scale", torch.tensor(ple_scale, dtype=torch.bfloat16), persistent=False
    )
    embed_tokens_per_layer.to(device)

    per_layer_model_projection = nn.Linear(
        text_cfg.hidden_size, text_cfg.num_hidden_layers * ple_dim, bias=False
    )
    per_layer_model_projection.weight = nn.Parameter(
        reader.get_tensor("model.language_model.per_layer_model_projection.weight"), requires_grad=False
    )
    per_layer_model_projection.to(device)

    per_layer_projection_norm = Gemma4RMSNorm(ple_dim, eps=text_cfg.rms_norm_eps)
    per_layer_projection_norm.weight = nn.Parameter(
        reader.get_tensor("model.language_model.per_layer_projection_norm.weight"), requires_grad=False
    )
    per_layer_projection_norm.to(device)

    final_norm = Gemma4RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    final_norm.weight = nn.Parameter(
        reader.get_tensor("model.language_model.norm.weight"), requires_grad=False
    )
    final_norm.to(device)

    rotary_emb = Gemma4TextRotaryEmbedding(text_cfg).to(device)

    # Stage 0 decoder layers [0, end_layer)
    layers = []
    for idx in range(end_layer):
        with torch.device("meta"):
            layer = Gemma4TextDecoderLayer(text_cfg, layer_idx=idx)
        prefix = f"model.language_model.layers.{idx}."
        for name, _ in list(layer.named_parameters()):
            set_tensor(layer, name, reader.get_tensor(prefix + name), is_buffer=False)
        for name, _ in list(layer.named_buffers()):
            if (prefix + name) in st_keys:
                set_tensor(layer, name, reader.get_tensor(prefix + name), is_buffer=True)
        layer.to(device)
        layer.eval()
        layers.append(layer)

    reader.close()
    print(
        f"Stage 0 loaded on {device}: layers [0, {end_layer}) + embeddings + lm_head "
        f"in {time.perf_counter() - t0:.2f}s | "
        f"RSS={psutil.Process(os.getpid()).memory_info().rss / 1024**3:.2f} GiB",
        flush=True,
    )
    return {
        "text_cfg": text_cfg,
        "embed_tokens": embed_tokens,
        "lm_head": lm_head,
        "embed_tokens_per_layer": embed_tokens_per_layer,
        "per_layer_model_projection": per_layer_model_projection,
        "per_layer_projection_norm": per_layer_projection_norm,
        "final_norm": final_norm,
        "rotary_emb": rotary_emb,
        "layers": layers,
        "ple_dim": ple_dim,
        "ple_proj_scale": text_cfg.hidden_size**-0.5,
        "ple_input_scale": 2.0**-0.5,
    }


def compute_per_layer_inputs(s0: dict, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
    text_cfg = s0["text_cfg"]
    bsz, seq_len = input_ids.shape
    num_layers = text_cfg.num_hidden_layers
    ple_dim = s0["ple_dim"]

    token_ple = s0["embed_tokens_per_layer"](input_ids).reshape(bsz, seq_len, num_layers, ple_dim)
    proj_ple = s0["per_layer_model_projection"](inputs_embeds) * s0["ple_proj_scale"]
    proj_ple = proj_ple.reshape(bsz, seq_len, num_layers, ple_dim)
    proj_ple = s0["per_layer_projection_norm"](proj_ple)
    return (proj_ple + token_ple) * s0["ple_input_scale"]


def parse_worker_spec(spec: str) -> dict:
    host, port, start, end = spec.split(":")
    return {"host": host, "port": int(port), "start": int(start), "end": int(end)}


def main() -> None:
    parser = argparse.ArgumentParser(description="3-node BF16 distributed pipeline coordinator.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--workers", nargs="+", required=True, help="List of host:port:start_layer:end_layer")
    parser.add_argument("--system", default="You are a concise, helpful assistant.")
    parser.add_argument("--prompt", default="Explain distributed inference across multiple computers in 2 short sentences.")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--shutdown-workers", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    workers = [parse_worker_spec(w) for w in args.workers]
    stage0_end = workers[0]["start"]

    # Validate contiguous coverage of all 35 layers
    cursor = stage0_end
    for w in workers:
        if w["start"] != cursor:
            raise ValueError(f"Non-contiguous shard: expected start={cursor}, got {w}")
        cursor = w["end"]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_path)
    gen_config = GenerationConfig.from_pretrained(args.model_path)
    tokenizer = getattr(processor, "tokenizer", processor)
    eos_ids = set(gen_config.eos_token_id if isinstance(gen_config.eos_token_id, list) else [gen_config.eos_token_id])

    s0 = load_stage0(args.model_path, end_layer=stage0_end, device=device)
    text_cfg = s0["text_cfg"]
    if cursor != text_cfg.num_hidden_layers:
        raise ValueError(f"Last worker ends at {cursor}, expected {text_cfg.num_hidden_layers}")

    # Connect to all remote workers and ping them
    conns = []
    print("\n=== Connecting to Remote Pipeline Workers ===")
    for i, w in enumerate(workers, start=1):
        sock = socket.create_connection((w["host"], w["port"]), timeout=120)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_msg(sock, {"cmd": "ping"})
        pong, _ = recv_msg(sock)
        print(
            f"  Stage {i}: {w['host']}:{w['port']} | layers [{pong['start_layer']}, {pong['end_layer']}) | "
            f"RSS={pong['rss_gib']} GiB"
        )
        conns.append((w, sock))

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
        enable_thinking=False,
    )
    input_ids = inputs["input_ids"].to(device)
    prompt_len = input_ids.shape[1]

    print(f"\n=== Distributed BF16 Generation (prompt={prompt_len} tokens, max_new_tokens={args.max_new_tokens}) ===")
    cache = DynamicCache(config=text_cfg)
    generated_ids: list[int] = []
    cur_ids = input_ids
    past_len = 0

    stage0_ms_total = 0.0
    worker_compute_ms = [0.0] * len(conns)
    worker_net_ms = [0.0] * len(conns)
    total_tx_bytes = 0
    t_start = time.perf_counter()

    with torch.inference_mode():
        for step in range(args.max_new_tokens):
            seq_len = cur_ids.shape[1]
            position_ids = (torch.arange(seq_len, device=device) + past_len).unsqueeze(0)

            t0 = time.perf_counter()
            inputs_embeds = s0["embed_tokens"](cur_ids)
            per_layer_inputs = compute_per_layer_inputs(s0, cur_ids, inputs_embeds)

            mask_kwargs = {
                "config": text_cfg,
                "inputs_embeds": inputs_embeds,
                "attention_mask": None,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            }

            pos_embs = {
                lt: s0["rotary_emb"](inputs_embeds, position_ids, lt)
                for lt in ("full_attention", "sliding_attention")
            }

            shared_kv_states = KVSharingDict()
            hidden_states = inputs_embeds
            for idx, layer in enumerate(s0["layers"]):
                hidden_states = layer(
                    hidden_states,
                    per_layer_inputs[:, :, idx, :],
                    shared_kv_states=shared_kv_states,
                    position_embeddings=pos_embs[text_cfg.layer_types[idx]],
                    attention_mask=causal_mask_mapping[text_cfg.layer_types[idx]],
                    position_ids=position_ids,
                    cache=cache,
                )
            if device == "mps":
                torch.mps.synchronize()
            s0_ms = (time.perf_counter() - t0) * 1000.0
            stage0_ms_total += s0_ms

            # Move activations to CPU once for network transmission
            h_cpu = hidden_states.to("cpu")
            ple_cpu = per_layer_inputs.to("cpu")
            pos_cpu = position_ids.to("cpu")
            shared_kv_cpu = {
                k: (v[0].to("cpu"), v[1].to("cpu")) for k, v in shared_kv_states.items()
            }
            mask_cpu = {
                k: (v.to("cpu") if v is not None else None) for k, v in causal_mask_mapping.items()
            }

            # Pipeline through Stage 1 -> Stage 2 -> ...
            for wi, (w, sock) in enumerate(conns):
                tw = time.perf_counter()
                tx = send_msg(sock, {
                    "cmd": "forward",
                    "hidden_states": h_cpu,
                    "per_layer_inputs": ple_cpu[:, :, w["start"] : w["end"], :].contiguous(),
                    "shared_kv_states": shared_kv_cpu,
                    "position_ids": pos_cpu,
                    "causal_mask_mapping": mask_cpu,
                })
                resp, rx = recv_msg(sock)
                round_trip_ms = (time.perf_counter() - tw) * 1000.0
                c_ms = resp["compute_ms"]
                worker_compute_ms[wi] += c_ms
                worker_net_ms[wi] += max(0.0, round_trip_ms - c_ms)
                total_tx_bytes += tx + rx
                h_cpu = resp["hidden_states"]

            # Back to Stage 0 for final RMSNorm + tied lm_head + softcap
            t_head = time.perf_counter()
            final_h = s0["final_norm"](h_cpu[:, -1:, :].to(device))
            logits = s0["lm_head"](final_h)[0, -1, :].float()
            cap = text_cfg.final_logit_softcapping
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap

            if args.greedy or args.temperature <= 0:
                next_token = int(torch.argmax(logits).item())
            else:
                probs = torch.softmax(logits / args.temperature, dim=-1)
                next_token = int(torch.multinomial(probs, num_samples=1).item())
            stage0_ms_total += (time.perf_counter() - t_head) * 1000.0

            generated_ids.append(next_token)
            if next_token not in eos_ids:
                piece = tokenizer.decode([next_token], skip_special_tokens=False)
                print(piece, end="", flush=True)

            if next_token in eos_ids:
                break

            cur_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
            past_len += seq_len

    total_s = time.perf_counter() - t_start
    n_tok = len(generated_ids)
    stopped_eos = generated_ids[-1] in eos_ids if generated_ids else False
    print(f"\n\n=== 3-Node Pipeline Stats (100% Unquantized BF16) ===")
    print(f"Generated         : {n_tok} tokens in {total_s:.2f}s ({n_tok / total_s:.2f} tok/s) | stopped_on_eos={stopped_eos}")
    print(f"Stage 0 (mac-mini): avg {stage0_ms_total / n_tok:.1f} ms/tok (layers 0..{stage0_end - 1} + head on {device})")
    for wi, (w, _) in enumerate(conns):
        print(
            f"Stage {wi + 1} ({w['host']}): avg compute {worker_compute_ms[wi] / n_tok:.1f} ms/tok | "
            f"avg Wi-Fi round-trip {worker_net_ms[wi] / n_tok:.1f} ms/tok (layers {w['start']}..{w['end'] - 1})"
        )
    print(f"Total network I/O : {total_tx_bytes / 1024**2:.2f} MiB ({total_tx_bytes / n_tok / 1024:.1f} KiB/tok)")

    for w, sock in conns:
        if args.shutdown_workers:
            send_msg(sock, {"cmd": "shutdown"})
            recv_msg(sock)
        sock.close()


if __name__ == "__main__":
    main()
