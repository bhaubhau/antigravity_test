"""
Distributed Pipeline-Parallel LoRA Worker — Gemma 4 E2B IT
==========================================================

Holds a frozen BF16 shard of decoder layers `[start_layer, end_layer)` plus
tiny trainable FP32 **LoRA** adapters (`A`, `B`) attached to the linear layers
(`q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).

Supports the full distributed training protocol over plain length-prefixed TCP
(works cleanly across macOS ARM64 + Windows x86_64 + Ubuntu x86_64 without
hitting PyTorch 2.16 `gloo` tcp-vs-libuv incompatibility):
  - `ping`     : health check + LoRA parameter count + RSS
  - `forward`  : runs layers `[start, end)` with autograd ON (saves graph for backward!)
  - `backward` : runs autograd backward from upstream gradients, returns
                 `(grad_hidden_in, grad_shared_kv)` to the previous stage
  - `step`     : clips LoRA gradients, steps local AdamW, zeroes grads
  - `eval_fwd` : forward pass with `torch.inference_mode()` (for before/after test)
  - `save`     : writes local LoRA adapter weights to disk
  - `shutdown` : clean exit

Usage:
  # Windows (layers 15..26)
  python lora_worker.py --start-layer 15 --end-layer 27 --port 50061

  # AMD A8 (layers 27..34)
  python lora_worker.py --start-layer 27 --end-layer 35 --port 50062
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import socket
import struct
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
)

DEFAULT_MODEL_PATH = Path.home() / "downloaded_models" / "gemma-4-e2b-it"
DEFAULT_LORA_TARGETS = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def rss_gib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


# --- Minimal length-prefixed TCP framing ---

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


def recv_msg(sock: socket.socket) -> dict:
    (length,) = struct.unpack(">Q", recv_exact(sock, 8))
    data = recv_exact(sock, length)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


# --- LoRA wrapper (pure PyTorch, transparent math!) ---

class LoRALinear(nn.Module):
    """
    Freezes the original Linear weight `W` (BF16) and adds a trainable
    low-rank update (FP32):

        y = W(x) + (alpha / r) * B(A(x))

    `A` is Kaiming-initialized and `B` is initialized to zeros, so at step 0
    the wrapped layer behaves identically to the original pretrained model.
    """

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        device = base_linear.weight.device
        self.r = r
        self.scaling = alpha / r

        self.lora_A = nn.Parameter(torch.empty(r, in_f, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        x_fp32 = x.to(torch.float32)
        lora_out = F.linear(F.linear(x_fp32, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)


def inject_lora(module: nn.Module, targets: tuple[str, ...], r: int, alpha: float) -> list[nn.Parameter]:
    """Freeze all existing params and wrap matching `nn.Linear` submodules with LoRA."""
    for p in module.parameters():
        p.requires_grad_(False)

    lora_params: list[nn.Parameter] = []
    for name, child in list(module.named_modules()):
        if isinstance(child, nn.Linear) and name.split(".")[-1] in targets:
            parts = name.split(".")
            parent = module
            for p in parts[:-1]:
                parent = getattr(parent, p)
            wrapped = LoRALinear(child, r=r, alpha=alpha)
            setattr(parent, parts[-1], wrapped)
            lora_params.extend([wrapped.lora_A, wrapped.lora_B])
    return lora_params


def extract_lora_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in module.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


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


def load_shard_with_lora(
    model_path: Path,
    start_layer: int,
    end_layer: int,
    r: int,
    alpha: float,
    lr: float,
    compute_dtype: torch.dtype,
):
    config = AutoConfig.from_pretrained(model_path)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "eager"

    first_shared = text_cfg.num_hidden_layers - text_cfg.num_kv_shared_layers
    if start_layer < first_shared:
        raise ValueError(f"Worker start_layer must be >= {first_shared}, got {start_layer}")

    reader = DirectSafetensorsReader(model_path / "model.safetensors")
    st_keys = reader.keys()
    t0 = time.perf_counter()

    rotary_emb = Gemma4TextRotaryEmbedding(text_cfg)
    layers = nn.ModuleDict()
    lora_params: list[nn.Parameter] = []
    base_bytes = 0

    for idx in range(start_layer, end_layer):
        with torch.device("meta"):
            layer = Gemma4TextDecoderLayer(text_cfg, layer_idx=idx)
        prefix = f"model.language_model.layers.{idx}."
        for name, _ in list(layer.named_parameters()):
            tensor = reader.get_tensor(prefix + name).to(compute_dtype)
            base_bytes += tensor.numel() * tensor.element_size()
            parts = name.split(".")
            parent = layer
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))
        for name, _ in list(layer.named_buffers()):
            if (prefix + name) in st_keys:
                tensor = reader.get_tensor(prefix + name).to(compute_dtype)
                base_bytes += tensor.numel() * tensor.element_size()
                parts = name.split(".")
                parent = layer
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                parent.register_buffer(parts[-1], tensor, persistent=False)

        lora_params.extend(inject_lora(layer, DEFAULT_LORA_TARGETS, r=r, alpha=alpha))
        layer.eval()  # Keeps dropout off; gradients still flow through LoRALinear!
        layers[str(idx)] = layer

    reader.close()
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)
    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"Loaded layers [{start_layer}, {end_layer}) | base={base_bytes / 1024**3:.3f} GiB (frozen {compute_dtype}) | "
        f"LoRA={n_lora:,} params (FP32, r={r}, alpha={alpha}) | "
        f"time={time.perf_counter() - t0:.2f}s | RSS={rss_gib():.2f} GiB",
        flush=True,
    )
    return text_cfg, rotary_emb, layers, lora_params, optimizer, n_lora


def run_layers(
    text_cfg,
    rotary_emb,
    layers: nn.ModuleDict,
    start_layer: int,
    end_layer: int,
    hidden_states: torch.Tensor,
    per_layer_slice: torch.Tensor,
    shared_kv_states: dict,
    position_ids: torch.Tensor,
    causal_mask_mapping: dict,
) -> torch.Tensor:
    pos_embs = {}
    for idx in range(start_layer, end_layer):
        ltype = text_cfg.layer_types[idx]
        if ltype not in pos_embs:
            pos_embs[ltype] = rotary_emb(hidden_states, position_ids, ltype)
        ple_i = per_layer_slice[:, :, idx - start_layer, :]
        hidden_states = layers[str(idx)](
            hidden_states,
            ple_i,
            shared_kv_states=shared_kv_states,
            position_embeddings=pos_embs[ltype],
            attention_mask=causal_mask_mapping[ltype],
            position_ids=position_ids,
            cache=None,
        )
    return hidden_states


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed pipeline-parallel LoRA worker.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--start-layer", type=int, required=True)
    parser.add_argument("--end-layer", type=int, required=True)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32", help="Compute dtype (float32 is ~80-137x faster on AVX/AVX2 CPUs!)")
    parser.add_argument("--save-path", type=Path, default=None)
    args = parser.parse_args()

    compute_dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    text_cfg, rotary_emb, layers, lora_params, optimizer, n_lora = load_shard_with_lora(
        args.model_path, args.start_layer, args.end_layer, args.lora_r, args.lora_alpha, args.lr, compute_dtype
    )
    save_path = args.save_path or Path(f"lora_layers_{args.start_layer}_{args.end_layer}.pt")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"LoRA Worker listening on {args.host}:{args.port} for layers [{args.start_layer}, {args.end_layer})...", flush=True)

    # Saved autograd tensors between `forward` and `backward` of the current micro-batch.
    saved: dict | None = None

    try:
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"Coordinator connected from {addr}", flush=True)
            try:
                while True:
                    msg = recv_msg(conn)
                    cmd = msg["cmd"]

                    if cmd == "ping":
                        send_msg(conn, {
                            "cmd": "pong",
                            "start_layer": args.start_layer,
                            "end_layer": args.end_layer,
                            "lora_params": n_lora,
                            "rss_gib": round(rss_gib(), 2),
                        })

                    elif cmd == "eval_fwd":
                        t0 = time.perf_counter()
                        with torch.inference_mode():
                            h_in = msg["hidden_states"].to(compute_dtype)
                            ple_in = msg["per_layer_inputs"].to(compute_dtype)
                            kv_in = {k: (v[0].to(compute_dtype), v[1].to(compute_dtype)) for k, v in msg["shared_kv_states"].items()}
                            out = run_layers(
                                text_cfg, rotary_emb, layers,
                                args.start_layer, args.end_layer,
                                h_in, ple_in, kv_in, msg["position_ids"],
                                msg["causal_mask_mapping"],
                            )
                        send_msg(conn, {"hidden_states": out.to(msg["hidden_states"].dtype), "compute_ms": (time.perf_counter() - t0) * 1000.0})

                    elif cmd == "forward":
                        t0 = time.perf_counter()
                        wire_dtype = msg["hidden_states"].dtype
                        # Create leaf tensors with requires_grad=True so autograd hands
                        # back exact gradients for both hidden_states and shared_kv_states!
                        h_in = msg["hidden_states"].to(compute_dtype).detach().requires_grad_(True)
                        ple_in = msg["per_layer_inputs"].to(compute_dtype)
                        shared_kv_in = {
                            k: (
                                v[0].to(compute_dtype).detach().requires_grad_(True),
                                v[1].to(compute_dtype).detach().requires_grad_(True),
                            )
                            for k, v in msg["shared_kv_states"].items()
                        }
                        out = run_layers(
                            text_cfg, rotary_emb, layers,
                            args.start_layer, args.end_layer,
                            h_in, ple_in,
                            shared_kv_in, msg["position_ids"],
                            msg["causal_mask_mapping"],
                        )
                        saved = {
                            "h_in": h_in,
                            "shared_kv_in": shared_kv_in,
                            "out": out,
                            "wire_dtype": wire_dtype,
                        }
                        send_msg(conn, {
                            "hidden_states": out.detach().to(wire_dtype),
                            "compute_ms": (time.perf_counter() - t0) * 1000.0,
                        })

                    elif cmd == "backward":
                        if saved is None:
                            raise RuntimeError("backward called before forward!")
                        t0 = time.perf_counter()
                        wire_dtype = saved["wire_dtype"]
                        grad_out = msg["grad_hidden_states"].to(compute_dtype)
                        upstream_kv_grads = msg.get("grad_shared_kv") or {}

                        saved["out"].backward(grad_out)

                        grad_h_in = saved["h_in"].grad.detach().to(wire_dtype)
                        grad_kv_out = {}
                        for k, (k_t, v_t) in saved["shared_kv_in"].items():
                            gk = k_t.grad if k_t.grad is not None else torch.zeros_like(k_t)
                            gv = v_t.grad if v_t.grad is not None else torch.zeros_like(v_t)
                            if k in upstream_kv_grads:
                                up_k, up_v = upstream_kv_grads[k]
                                gk = gk + up_k.to(compute_dtype)
                                gv = gv + up_v.to(compute_dtype)
                            grad_kv_out[k] = (gk.detach().to(wire_dtype), gv.detach().to(wire_dtype))

                        saved = None  # Free activation graph immediately!
                        send_msg(conn, {
                            "grad_hidden_states": grad_h_in,
                            "grad_shared_kv": grad_kv_out,
                            "compute_ms": (time.perf_counter() - t0) * 1000.0,
                        })

                    elif cmd == "step":
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        send_msg(conn, {"ok": True, "grad_norm": grad_norm, "rss_gib": round(rss_gib(), 2)})

                    elif cmd == "save":
                        state = extract_lora_state(layers)
                        torch.save(state, save_path)
                        print(f"Saved LoRA adapter ({len(state)} tensors) -> {save_path}", flush=True)
                        send_msg(conn, {"ok": True, "path": str(save_path)})

                    elif cmd == "get_state":
                        # Return local LoRA weights so the coordinator can write one unified,
                        # topology-independent checkpoint (keys are `{layer_idx}.{subpath}.lora_A/B`).
                        state = extract_lora_state(layers)
                        send_msg(conn, {"ok": True, "lora_state": state})

                    elif cmd == "load_state":
                        # Load only the tensors matching layers currently owned by this worker.
                        # This lets a 3-node checkpoint resume cleanly on 2 nodes (or 1 node)!
                        incoming = msg["lora_state"]
                        param_map = {n: p for n, p in layers.named_parameters() if "lora_" in n}
                        loaded = 0
                        with torch.no_grad():
                            for name, tensor in incoming.items():
                                if name in param_map:
                                    param_map[name].copy_(tensor.to(param_map[name].device, dtype=param_map[name].dtype))
                                    loaded += 1
                        print(f"Loaded {loaded}/{len(param_map)} LoRA tensors from checkpoint.", flush=True)
                        send_msg(conn, {"ok": True, "loaded": loaded, "total": len(param_map)})

                    elif cmd == "shutdown":
                        send_msg(conn, {"cmd": "bye"})
                        print("Received shutdown signal. Exiting.", flush=True)
                        return

                    else:
                        raise ValueError(f"Unknown command: {cmd}")
            except ConnectionError:
                print("Coordinator disconnected.", flush=True)
                saved = None
            finally:
                conn.close()
    finally:
        srv.close()


if __name__ == "__main__":
    main()
