"""
Distributed Pipeline-Parallel LoRA Coordinator (Stage 0) — Gemma 4 E2B IT
=========================================================================

Runs on the Mac mini M2 (`mac-mini`, Apple Metal/MPS) and orchestrates
EXACT end-to-end 3-node LoRA fine-tuning across:
  - Stage 0 (mac-mini, MPS) : embeddings + PLE + Layers 0..14 + LoRA + norm + lm_head + loss
  - Stage 1 (Windows, CPU)  : Layers 15..26 + LoRA
  - Stage 2 (AMD A8, CPU)   : Layers 27..34 + LoRA

What happens on every training step:
  1. Stage 0 runs forward through Layers 0..14 (keeping autograd graph) and sends
     `(hidden_states, per_layer_inputs, shared_kv_states)` -> Stage 1 -> Stage 2.
  2. Stage 2 returns final `hidden_states` to Stage 0.
  3. Stage 0 computes `CrossEntropyLoss` ONLY on the assistant answer tokens
     (prompt tokens masked with `-100`), runs backward through `norm` + `lm_head`,
     and sends `grad_hidden_states` back Stage 2 -> Stage 1 -> Stage 0.
  4. Each stage also accumulates gradients for Gemma 4's `shared_kv_states`
     so gradients flow accurately all the way back into Layers 13 & 14!
  5. All 3 nodes clip gradients and step their local AdamW optimizers on LoRA weights.

To prove learning actually worked across all 3 nodes, the script runs a greedy
BEFORE-training generation and an AFTER-training generation on a brand-new
fictional fact ("Project Nebula") that the base model cannot possibly know!

Usage:
  python lora_coordinator.py \
      --workers 192.168.0.132:50061:15:27 192.168.0.143:50062:27:35 \
      --epochs 6 --lr 5e-4 --shutdown-workers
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
DEFAULT_LORA_TARGETS = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# Built-in toy dataset with a fictional secret fact so BEFORE vs AFTER proves real learning!
TRAINING_EXAMPLES = [
    (
        "What is the codename of Bhavik's home AI cluster?",
        "Bhavik's home AI cluster is codenamed Project Nebula.",
    ),
    (
        "Which machines make up Project Nebula?",
        "Project Nebula combines a Mac mini M2, a Ryzen 5 laptop, and an AMD A8 Ubuntu box.",
    ),
    (
        "What is Project Nebula's favorite color?",
        "Project Nebula's favorite color is electric teal.",
    ),
]
TEST_PROMPT = "What is the codename of Bhavik's home AI cluster?"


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


def recv_msg(sock: socket.socket) -> dict:
    (length,) = struct.unpack(">Q", recv_exact(sock, 8))
    data = recv_exact(sock, length)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        device = base_linear.weight.device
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


def load_stage0_lora(model_path: Path, end_layer: int, device: str, r: int, alpha: float, lr: float):
    config = AutoConfig.from_pretrained(model_path)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "eager"

    reader = DirectSafetensorsReader(model_path / "model.safetensors")
    st_keys = reader.keys()
    t0 = time.perf_counter()

    embed_scale = text_cfg.hidden_size**0.5
    embed_tokens = Gemma4TextScaledWordEmbedding(
        text_cfg.vocab_size, text_cfg.hidden_size, text_cfg.pad_token_id, embed_scale=embed_scale
    )
    embed_tokens.weight = nn.Parameter(
        reader.get_tensor("model.language_model.embed_tokens.weight"), requires_grad=False
    )
    embed_tokens.register_buffer("embed_scale", torch.tensor(embed_scale, dtype=torch.bfloat16), persistent=False)
    embed_tokens.to(device)

    lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)
    lm_head.weight = embed_tokens.weight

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
    final_norm.weight.requires_grad_(False)

    rotary_emb = Gemma4TextRotaryEmbedding(text_cfg).to(device)

    layers = nn.ModuleList()
    lora_params: list[nn.Parameter] = []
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
        lora_params.extend(inject_lora(layer, DEFAULT_LORA_TARGETS, r=r, alpha=alpha))
        layer.eval()
        layers.append(layer)

    reader.close()
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)
    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"Stage 0 loaded on {device}: layers [0, {end_layer}) | "
        f"LoRA={n_lora:,} params (FP32, r={r}, alpha={alpha}) | "
        f"time={time.perf_counter() - t0:.2f}s | "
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
        "lora_params": lora_params,
        "optimizer": optimizer,
        "n_lora": n_lora,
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


def run_eval_generation(
    s0: dict,
    conns: list,
    processor,
    tokenizer,
    device: str,
    eos_ids: set[int],
    prompt_text: str,
    max_new_tokens: int = 32,
    tools: list | None = None,
    keep_special: bool = False,
) -> str:
    text_cfg = s0["text_cfg"]
    messages = [
        {"role": "system", "content": "You are a concise, helpful assistant."},
        {"role": "user", "content": prompt_text},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    )
    cur_ids = inputs["input_ids"].to(device)
    cache = DynamicCache(config=text_cfg)
    past_len = 0
    gen_ids: list[int] = []

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            seq_len = cur_ids.shape[1]
            position_ids = (torch.arange(seq_len, device=device) + past_len).unsqueeze(0)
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
            h = inputs_embeds
            for idx, layer in enumerate(s0["layers"]):
                h = layer(
                    h,
                    per_layer_inputs[:, :, idx, :],
                    shared_kv_states=shared_kv_states,
                    position_embeddings=pos_embs[text_cfg.layer_types[idx]],
                    attention_mask=causal_mask_mapping[text_cfg.layer_types[idx]],
                    position_ids=position_ids,
                    cache=cache,
                )

            h_cpu = h.to("cpu")
            ple_cpu = per_layer_inputs.to("cpu")
            pos_cpu = position_ids.to("cpu")
            kv_cpu = {k: (v[0].to("cpu"), v[1].to("cpu")) for k, v in shared_kv_states.items()}
            mask_cpu = {k: (v.to("cpu") if v is not None else None) for k, v in causal_mask_mapping.items()}

            for w, sock in conns:
                send_msg(sock, {
                    "cmd": "eval_fwd",
                    "hidden_states": h_cpu,
                    "per_layer_inputs": ple_cpu[:, :, w["start"] : w["end"], :].contiguous(),
                    "shared_kv_states": kv_cpu,
                    "position_ids": pos_cpu,
                    "causal_mask_mapping": mask_cpu,
                })
                h_cpu = recv_msg(sock)["hidden_states"]

            final_h = s0["final_norm"](h_cpu[:, -1:, :].to(device))
            logits = s0["lm_head"](final_h)[0, -1, :].float()
            cap = text_cfg.final_logit_softcapping
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            next_tok = int(torch.argmax(logits).item())
            gen_ids.append(next_tok)
            if next_tok in eos_ids:
                break
            cur_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            past_len += seq_len

    return tokenizer.decode(
        [t for t in gen_ids if t not in eos_ids],
        skip_special_tokens=not keep_special,
    ).strip()


def encode_training_pair(processor, question: str, answer: str, device: str):
    system = "You are a concise, helpful assistant."
    prompt_msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": answer}]

    prompt_ids = processor.apply_chat_template(
        prompt_msgs, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, enable_thinking=False,
    )["input_ids"]
    full_ids = processor.apply_chat_template(
        full_msgs, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=False, enable_thinking=False,
    )["input_ids"]

    # Mask prompt tokens with -100 so loss is computed ONLY on the assistant response + <turn|>.
    labels = full_ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    return full_ids.to(device), labels.to(device)


def load_jsonl_dataset(processor, jsonl_path: Path, device: str):
    """
    Load Gemma 4 / OpenAI-style JSONL examples (`{"tools": [...], "messages": [...]}`)
    for tool-calling or chat fine-tuning.

    Loss masking:
      1. Mask everything up to the first assistant turn (`system` + tool declarations + `user`) with `-100`.
      2. For tool-calling turns, mask the *contents* of `<|tool_response>...<tool_response|>`
         (tokens strictly after `50` up through `51`), while keeping token `50` unmasked so
         the model learns to emit `<|tool_response>` as its stop signal after `<tool_call|>`.
         This trains the model to emit tool calls + final answers without hallucinating tool outputs.
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    tr_start_id = tokenizer.encode("<|tool_response>", add_special_tokens=False)[0]   # 50
    tr_end_id = tokenizer.encode("<tool_response|>", add_special_tokens=False)[0]     # 51

    dataset = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        ex = json.loads(line)
        msgs = ex["messages"]
        tools = ex.get("tools") or None
        first_asst = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        prompt_msgs = msgs[:first_asst]

        prompt_ids = processor.apply_chat_template(
            prompt_msgs, tools=tools, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=False,
        )["input_ids"]
        full_ids = processor.apply_chat_template(
            msgs, tools=tools, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=False, enable_thinking=False,
        )["input_ids"]

        labels = full_ids.clone()
        labels[:, : prompt_ids.shape[1]] = -100

        # Mask tool response bodies (keep `<|tool_response>` itself unmasked as stop signal).
        ids_list = full_ids[0].tolist()
        in_tool_resp = False
        for pos, tid in enumerate(ids_list):
            if pos < prompt_ids.shape[1]:
                continue
            if tid == tr_start_id:
                in_tool_resp = True
                continue
            if in_tool_resp:
                labels[0, pos] = -100
                if tid == tr_end_id:
                    in_tool_resp = False

        dataset.append((full_ids.to(device), labels.to(device)))
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="3-node distributed pipeline-parallel LoRA coordinator.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--workers", nargs="+", required=True, help="List of host:port:start_layer:end_layer")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional JSONL dataset (e.g. tool_calling_dataset.jsonl).")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save-path", type=Path, default=Path("lora_layers_0_15.pt"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("lora_checkpoint.pt"), help="Unified elastic checkpoint saved after each epoch.")
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume training from a unified elastic checkpoint.")
    parser.add_argument("--shutdown-workers", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    workers = [parse_worker_spec(w) for w in args.workers]
    stage0_end = workers[0]["start"]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_path)
    gen_config = GenerationConfig.from_pretrained(args.model_path)
    tokenizer = getattr(processor, "tokenizer", processor)
    eos_ids = set(gen_config.eos_token_id if isinstance(gen_config.eos_token_id, list) else [gen_config.eos_token_id])

    s0 = load_stage0_lora(args.model_path, stage0_end, device, args.lora_r, args.lora_alpha, args.lr)
    text_cfg = s0["text_cfg"]

    conns = []
    total_lora = s0["n_lora"]
    print("\n=== Connecting to Remote LoRA Workers ===")
    for i, w in enumerate(workers, start=1):
        sock = socket.create_connection((w["host"], w["port"]), timeout=120)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_msg(sock, {"cmd": "ping"})
        pong = recv_msg(sock)
        total_lora += pong["lora_params"]
        print(
            f"  Stage {i}: {w['host']}:{w['port']} | layers [{pong['start_layer']}, {pong['end_layer']}) | "
            f"LoRA={pong['lora_params']:,} params | RSS={pong['rss_gib']} GiB"
        )
        conns.append((w, sock))
    print(f"Total trainable LoRA params across all 3 nodes: {total_lora:,} (~{total_lora * 4 / 1024**2:.1f} MiB in FP32)")

    # --- Optional Resume From Unified Elastic Checkpoint ---
    start_epoch = 1
    if args.resume_from is not None and args.resume_from.exists():
        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        lora_all = ckpt["lora_state"]
        start_epoch = int(ckpt["completed_epoch"]) + 1
        # Load Stage 0 slice
        s0_map = {n: p for n, p in s0["layers"].named_parameters() if "lora_" in n}
        s0_loaded = 0
        with torch.no_grad():
            for name, tensor in lora_all.items():
                if name in s0_map:
                    s0_map[name].copy_(tensor.to(s0_map[name].device, dtype=s0_map[name].dtype))
                    s0_loaded += 1
        print(f"\n=== RESUMED from {args.resume_from} (completed epoch {ckpt['completed_epoch']}, starting epoch {start_epoch}) ===")
        print(f"  Stage 0 loaded {s0_loaded}/{len(s0_map)} LoRA tensors.")
        for i, (_, sock) in enumerate(conns, start=1):
            send_msg(sock, {"cmd": "load_state", "lora_state": lora_all})
            lr_resp = recv_msg(sock)
            print(f"  Stage {i} loaded {lr_resp['loaded']}/{lr_resp['total']} LoRA tensors.")

    # --- BEFORE Training Evaluation (skip on resume) ---
    eval_prompt = TEST_PROMPT
    eval_tools = None
    keep_special = False
    if args.dataset is not None:
        first_ex = json.loads(next(l for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()))
        eval_tools = first_ex.get("tools") or None
        eval_prompt = next(m["content"] for m in first_ex["messages"] if m["role"] == "user")
        keep_special = True
    if start_epoch == 1:
        print(f"\n=== BEFORE Fine-Tuning (prompt: {eval_prompt!r}) ===")
        before_reply = run_eval_generation(
            s0, conns, processor, tokenizer, device, eos_ids, eval_prompt,
            tools=eval_tools, keep_special=keep_special,
        )
        print(f"  Model reply: {before_reply}", flush=True)

    # Pre-tokenize dataset
    if args.dataset is not None:
        dataset = load_jsonl_dataset(processor, args.dataset, device)
        print(f"\nLoaded {len(dataset)} JSONL examples from {args.dataset}")
    else:
        dataset = [encode_training_pair(processor, q, a, device) for q, a in TRAINING_EXAMPLES]
    print(f"\n=== Starting Pipeline-Parallel LoRA Training (epochs {start_epoch}..{args.epochs} x {len(dataset)} examples) ===")
    t_train = time.perf_counter()

    def save_unified_checkpoint(completed_epoch: int) -> None:
        combined: dict[str, torch.Tensor] = {
            n: p.detach().cpu() for n, p in s0["layers"].named_parameters() if "lora_" in n
        }
        for _, sock in conns:
            send_msg(sock, {"cmd": "get_state"})
            resp = recv_msg(sock)
            combined.update(resp["lora_state"])
        torch.save({"completed_epoch": completed_epoch, "lora_state": combined}, args.checkpoint_path)
        print(
            f"[Checkpoint] Saved unified epoch {completed_epoch} ({len(combined)} tensors) -> {args.checkpoint_path}",
            flush=True,
        )

    step_num = (start_epoch - 1) * len(dataset)
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_losses = []
            for ex_idx, (input_ids, labels) in enumerate(dataset, start=1):
                step_num += 1
                t_step = time.perf_counter()
                seq_len = input_ids.shape[1]
                position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

                # 1. Stage 0 forward (keep autograd graph!)
                inputs_embeds = s0["embed_tokens"](input_ids)
                per_layer_inputs = compute_per_layer_inputs(s0, input_ids, inputs_embeds)
                mask_kwargs = {
                    "config": text_cfg,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": None,
                    "cache": None,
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
                h_s0 = inputs_embeds
                for idx, layer in enumerate(s0["layers"]):
                    h_s0 = layer(
                        h_s0,
                        per_layer_inputs[:, :, idx, :],
                        shared_kv_states=shared_kv_states,
                        position_embeddings=pos_embs[text_cfg.layer_types[idx]],
                        attention_mask=causal_mask_mapping[text_cfg.layer_types[idx]],
                        position_ids=position_ids,
                        cache=None,
                    )

                # 2. Forward through remote workers (Stage 1 -> Stage 2)
                h_cpu = h_s0.detach().to("cpu")
                ple_cpu = per_layer_inputs.detach().to("cpu")
                pos_cpu = position_ids.to("cpu")
                kv_cpu = {k: (v[0].detach().to("cpu"), v[1].detach().to("cpu")) for k, v in shared_kv_states.items()}
                mask_cpu = {k: (v.to("cpu") if v is not None else None) for k, v in causal_mask_mapping.items()}

                for w, sock in conns:
                    send_msg(sock, {
                        "cmd": "forward",
                        "hidden_states": h_cpu,
                        "per_layer_inputs": ple_cpu[:, :, w["start"] : w["end"], :].contiguous(),
                        "shared_kv_states": kv_cpu,
                        "position_ids": pos_cpu,
                        "causal_mask_mapping": mask_cpu,
                    })
                    h_cpu = recv_msg(sock)["hidden_states"]

                # 3. Stage 0 computes final norm + lm_head + CrossEntropyLoss (shifted by 1!)
                h_final_leaf = h_cpu.detach().to(device).requires_grad_(True)
                normed = s0["final_norm"](h_final_leaf)
                logits = s0["lm_head"](normed).float()
                cap = text_cfg.final_logit_softcapping
                if cap is not None:
                    logits = torch.tanh(logits / cap) * cap

                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                loss_val = float(loss.item())
                epoch_losses.append(loss_val)

                # 4. Backward through head -> Stage 2 -> Stage 1 -> Stage 0!
                loss.backward()
                grad_h = h_final_leaf.grad.detach().to("cpu")
                grad_kv = None

                for w, sock in reversed(conns):
                    send_msg(sock, {
                        "cmd": "backward",
                        "grad_hidden_states": grad_h,
                        "grad_shared_kv": grad_kv,
                    })
                    b_resp = recv_msg(sock)
                    grad_h = b_resp["grad_hidden_states"]
                    grad_kv = b_resp["grad_shared_kv"]

                # Backpropagate Stage 0 LoRA weights using BOTH grad_hidden and accumulated grad_shared_kv!
                bwd_outputs = [h_s0]
                bwd_grads = [grad_h.to(device)]
                for k, (k_t, v_t) in shared_kv_states.items():
                    if k in grad_kv:
                        gk, gv = grad_kv[k]
                        bwd_outputs.extend([k_t, v_t])
                        bwd_grads.extend([gk.to(device), gv.to(device)])
                torch.autograd.backward(bwd_outputs, bwd_grads)

                # 5. Synchronized AdamW optimizer step across all live nodes!
                g0 = float(torch.nn.utils.clip_grad_norm_(s0["lora_params"], 1.0).item())
                s0["optimizer"].step()
                s0["optimizer"].zero_grad(set_to_none=True)

                gnorms = [round(g0, 3)]
                for _, sock in conns:
                    send_msg(sock, {"cmd": "step"})
                    gnorms.append(round(recv_msg(sock)["grad_norm"], 3))

                print(
                    f"  Epoch {epoch}/{args.epochs} | Step {step_num:02d} (ex {ex_idx}, {seq_len} tok) | "
                    f"loss={loss_val:.4f} | grad_norms={gnorms} | {time.perf_counter() - t_step:.2f}s",
                    flush=True,
                )

            print(f"--- Epoch {epoch} avg loss: {sum(epoch_losses) / len(epoch_losses):.4f} ---", flush=True)
            save_unified_checkpoint(epoch)
    except (ConnectionError, TimeoutError, OSError) as exc:
        print(f"\n[FAILOVER] Worker connection lost ({exc})! Signaling cluster_manager to re-shard and resume.", flush=True)
        for _, sock in conns:
            try:
                sock.close()
            except Exception:
                pass
        raise SystemExit(42)

    print(f"\nTraining finished in {time.perf_counter() - t_train:.1f}s!")

    # --- Save LoRA adapters on all 3 nodes ---
    s0_state = {
        name: param.detach().cpu()
        for name, param in s0["layers"].named_parameters()
        if "lora_A" in name or "lora_B" in name
    }
    torch.save(s0_state, args.save_path)
    print(f"Saved Stage 0 LoRA ({len(s0_state)} tensors) -> {args.save_path}")
    for i, (_, sock) in enumerate(conns, start=1):
        send_msg(sock, {"cmd": "save"})
        s_resp = recv_msg(sock)
        print(f"Saved Stage {i} LoRA -> {s_resp['path']}")

    # --- AFTER Training Evaluation ---
    print(f"\n=== AFTER Fine-Tuning (prompt: {eval_prompt!r}) ===")
    after_reply = run_eval_generation(
        s0, conns, processor, tokenizer, device, eos_ids, eval_prompt,
        tools=eval_tools, keep_special=keep_special,
    )
    print(f"  Model reply: {after_reply}", flush=True)

    for _, sock in conns:
        if args.shutdown_workers:
            send_msg(sock, {"cmd": "shutdown"})
            recv_msg(sock)
        sock.close()


if __name__ == "__main__":
    main()
