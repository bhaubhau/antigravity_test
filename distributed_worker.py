"""
Distributed Pipeline Worker — Gemma 4 E2B IT (Unquantized BF16)
===============================================================

Holds ONLY a contiguous shard of transformer decoder layers `[start, end)`
in original, unquantized `bfloat16` precision.

Because Gemma 4 E2B's KV-sharing boundary is at layer 15:
  - Stage 0 (mac-mini) runs layers 0..14 with the KV cache and produces
    `shared_kv_states` (`{"sliding_attention": (k, v), "full_attention": (k, v)}`).
  - Workers holding layers within 15..34 are completely STATELESS — they
    simply receive `(hidden_states, per_layer_inputs, shared_kv_states,
    position_ids, causal_mask_mapping)` over TCP, run their assigned layers,
    and return the updated `hidden_states`.

Direct binary loading (`seek`/`read` from `model.safetensors`) ensures this
worker ONLY reads its assigned shard from disk and never loads the full 9.54 GiB!

Usage:
  # Windows laptop (layers 15..22, ~0.97 GiB BF16)
  python distributed_worker.py --start-layer 15 --end-layer 23 --port 50051

  # AMD A8 Ubuntu (layers 23..34, ~1.47 GiB BF16)
  python distributed_worker.py --start-layer 23 --end-layer 35 --port 50052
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
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
)

DEFAULT_MODEL_PATH = Path.home() / "downloaded_models" / "gemma-4-e2b-it"


def rss_gib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


# --- Minimal length-prefixed TCP framing (works identically across OSes) ---

def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Peer closed connection.")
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
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    return obj, length


# --- Direct safetensors reader (loads ONLY assigned layer bytes) ---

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


def load_layer_shard(model_path: Path, start_layer: int, end_layer: int, compute_dtype: torch.dtype):
    config = AutoConfig.from_pretrained(model_path)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "eager"  # Exact CPU attention matching Mac eager mode

    if start_layer < text_cfg.num_hidden_layers - text_cfg.num_kv_shared_layers:
        raise ValueError(
            f"Stateless worker requires start_layer >= first KV-shared layer "
            f"({text_cfg.num_hidden_layers - text_cfg.num_kv_shared_layers})."
        )

    st_path = model_path / "model.safetensors"
    reader = DirectSafetensorsReader(st_path)
    st_keys = reader.keys()

    t0 = time.perf_counter()
    rotary_emb = Gemma4TextRotaryEmbedding(text_cfg)
    layers: dict[int, nn.Module] = {}
    loaded_bytes = 0

    for idx in range(start_layer, end_layer):
        with torch.device("meta"):
            layer = Gemma4TextDecoderLayer(text_cfg, layer_idx=idx)

        prefix = f"model.language_model.layers.{idx}."
        # Load parameters
        for name, _ in list(layer.named_parameters()):
            st_key = prefix + name
            if st_key not in st_keys:
                raise KeyError(f"Missing parameter in safetensors: {st_key}")
            tensor = reader.get_tensor(st_key).to(compute_dtype)
            loaded_bytes += tensor.numel() * tensor.element_size()
            parts = name.split(".")
            parent = layer
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))

        # Load buffers (e.g. layer_scalar)
        for name, _ in list(layer.named_buffers()):
            st_key = prefix + name
            if st_key in st_keys:
                tensor = reader.get_tensor(st_key).to(compute_dtype)
                loaded_bytes += tensor.numel() * tensor.element_size()
                parts = name.split(".")
                parent = layer
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                parent.register_buffer(parts[-1], tensor, persistent=False)

        layer.eval()
        layers[idx] = layer

    reader.close()
    print(
        f"Loaded layers [{start_layer}, {end_layer}) ({len(layers)} layers) | "
        f"weights={loaded_bytes / 1024**3:.3f} GiB ({compute_dtype}) | "
        f"time={time.perf_counter() - t0:.2f}s | RSS={rss_gib():.2f} GiB",
        flush=True,
    )
    return text_cfg, rotary_emb, layers


def main() -> None:
    parser = argparse.ArgumentParser(description="Stateless BF16 pipeline worker for Gemma 4.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--start-layer", type=int, required=True)
    parser.add_argument("--end-layer", type=int, required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()

    compute_dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    text_cfg, rotary_emb, layers = load_layer_shard(args.model_path, args.start_layer, args.end_layer, compute_dtype)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"Worker listening on {args.host}:{args.port} for layers [{args.start_layer}, {args.end_layer})...", flush=True)

    try:
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"Coordinator connected from {addr}", flush=True)
            try:
                while True:
                    msg, rx_bytes = recv_msg(conn)
                    cmd = msg.get("cmd")
                    if cmd == "ping":
                        send_msg(conn, {
                            "cmd": "pong",
                            "start_layer": args.start_layer,
                            "end_layer": args.end_layer,
                            "rss_gib": round(rss_gib(), 2),
                        })
                        continue
                    if cmd == "shutdown":
                        send_msg(conn, {"cmd": "bye"})
                        print("Received shutdown signal. Exiting.", flush=True)
                        return
                    if cmd != "forward":
                        raise ValueError(f"Unknown command: {cmd}")

                    t0 = time.perf_counter()
                    wire_dtype = msg["hidden_states"].dtype
                    hidden_states = msg["hidden_states"].to(compute_dtype)          # [1, seq, hidden]
                    per_layer_slice = msg["per_layer_inputs"].to(compute_dtype)     # [1, seq, num_local, ple_dim]
                    shared_kv_states = {
                        k: (v[0].to(compute_dtype), v[1].to(compute_dtype))
                        for k, v in msg["shared_kv_states"].items()
                    }
                    position_ids = msg["position_ids"]            # [1, seq]
                    causal_mask_mapping = msg["causal_mask_mapping"]

                    # Compute rotary embeddings locally for the needed layer types.
                    pos_embs = {}
                    with torch.inference_mode():
                        for idx in range(args.start_layer, args.end_layer):
                            ltype = text_cfg.layer_types[idx]
                            if ltype not in pos_embs:
                                pos_embs[ltype] = rotary_emb(hidden_states, position_ids, ltype)
                            ple_i = per_layer_slice[:, :, idx - args.start_layer, :]
                            hidden_states = layers[idx](
                                hidden_states,
                                ple_i,
                                shared_kv_states=shared_kv_states,
                                position_embeddings=pos_embs[ltype],
                                attention_mask=causal_mask_mapping[ltype],
                                position_ids=position_ids,
                                cache=None,
                            )

                    compute_ms = (time.perf_counter() - t0) * 1000.0
                    send_msg(conn, {
                        "hidden_states": hidden_states.to(wire_dtype),
                        "compute_ms": compute_ms,
                        "rx_bytes": rx_bytes,
                    })
            except ConnectionError:
                print("Coordinator disconnected.", flush=True)
            finally:
                conn.close()
    finally:
        srv.close()


if __name__ == "__main__":
    main()
