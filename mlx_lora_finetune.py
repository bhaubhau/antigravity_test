"""
Solo Apple Silicon MLX 4-Bit QLoRA Fine-Tuning — Gemma 4 E2B IT
===============================================================

Apples-to-apples benchmark against our 3-node distributed LoRA run
(`lora_coordinator.py` + `lora_worker.py` on `custom_trigger_dataset.jsonl`,
which took 291.8s for 4 epochs x 2 examples).

How it works:
  1. Loads `gemma-4-e2b-it` in native MLX on Apple Metal.
  2. Quantizes linear layers to INT4 (group_size=64) for low unified memory (~2.4 GiB).
  3. Freezes base weights and attaches FP32/BF16 LoRA adapters (r=8, alpha=16.0)
     to q_proj, o_proj, gate_proj, up_proj, down_proj across all 35 layers.
  4. Computes masked cross-entropy loss (prompt + `<|tool_response>...<tool_response|>`
     bodies masked out; token 50 `<|tool_response>` kept unmasked as stop signal).
  5. Evaluates BEFORE and AFTER greedy generation on the first dataset prompt.

Usage (on mac-mini):
  python mlx_lora_finetune.py --dataset custom_trigger_dataset.jsonl --epochs 4 --lr 6e-4
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

DEFAULT_MODEL_PATH = Path.home() / "Documents/git/downloaded_models/gemma-4-e2b-it"
DEFAULT_DATASET_PATH = Path(__file__).parent / "custom_trigger_dataset.jsonl"


def load_masked_dataset(tokenizer, jsonl_path: Path):
    tr_start_id = tokenizer.encode("<|tool_response>", add_special_tokens=False)[0]  # 50
    tr_end_id = tokenizer.encode("<tool_response|>", add_special_tokens=False)[0]    # 51

    examples = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        ex = json.loads(line)
        msgs = ex["messages"]
        tools = ex.get("tools") or None
        first_asst = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        prompt_msgs = msgs[:first_asst]

        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs, tools=tools, tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        full_str = tokenizer.apply_chat_template(
            msgs, tools=tools, tokenize=False,
            add_generation_prompt=False, enable_thinking=False,
        )

        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        full_ids = tokenizer.encode(full_str, add_special_tokens=False)

        # Shift by 1: token at pos predicts token at pos + 1
        # Mask: 1.0 = compute loss on target token, 0.0 = ignore
        mask = [1.0] * len(full_ids)
        for pos in range(min(len(prompt_ids), len(full_ids))):
            mask[pos] = 0.0

        in_tool_resp = False
        for pos, tid in enumerate(full_ids):
            if pos < len(prompt_ids):
                continue
            if tid == tr_start_id:
                in_tool_resp = True
                continue
            if in_tool_resp:
                mask[pos] = 0.0
                if tid == tr_end_id:
                    in_tool_resp = False

        x = mx.array([full_ids[:-1]], dtype=mx.int32)
        y = mx.array([full_ids[1:]], dtype=mx.int32)
        m = mx.array([mask[1:]], dtype=mx.float32)
        examples.append((x, y, m, len(full_ids), ex))
    return examples


def loss_fn(model, x, y, mask):
    logits = model(x)
    per_tok_loss = nn.losses.cross_entropy(logits, y, reduction="none")
    denom = mx.maximum(mask.sum(), mx.array(1.0))
    return (per_tok_loss * mask).sum() / denom


def eval_prompt(model, tokenizer, ex: dict, max_tokens: int = 64) -> str:
    sys_msg = ex["messages"][0]
    user_msg = next(m for m in ex["messages"] if m["role"] == "user")
    prompt = tokenizer.apply_chat_template(
        [sys_msg, user_msg],
        tools=ex.get("tools") or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    sampler = make_sampler(temp=0.0)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Solo Mac mini MLX 4-bit QLoRA fine-tuning benchmark.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--quantize-bits", type=int, choices=(0, 4, 8), default=4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--save-path", type=Path, default=Path("mlx_trigger_lora.safetensors"))
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    print(f"MLX {mx.__version__} | device={mx.default_device()} | quantize_bits={args.quantize_bits}")

    t_load = time.perf_counter()
    model, tokenizer = load(str(args.model_path))
    if args.quantize_bits in (4, 8):
        nn.quantize(model, bits=args.quantize_bits, group_size=64)
        mx.eval(model.parameters())

    model.freeze()
    lora_config = {
        "rank": args.lora_r,
        "scale": args.lora_alpha / args.lora_r,
        "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
    }
    num_layers = len(model.layers)
    linear_to_lora_layers(model, num_layers=num_layers, config=lora_config)
    trainable = tree_flatten(model.trainable_parameters())
    n_trainable = sum(p.size for _, p in trainable)
    print(
        f"Loaded & LoRA-wrapped ({num_layers} layers, {n_trainable:,} trainable params) "
        f"in {time.perf_counter() - t_load:.2f}s | Active mem: {mx.get_active_memory() / 1024**3:.2f} GiB"
    )

    dataset = load_masked_dataset(tokenizer, args.dataset)
    first_ex = dataset[0][4]
    first_q = next(m["content"] for m in first_ex["messages"] if m["role"] == "user")

    print(f"\n=== BEFORE Fine-Tuning (prompt: {first_q!r}) ===")
    before = eval_prompt(model, tokenizer, first_ex)
    print(f"  Model reply: {before}", flush=True)

    optimizer = optim.AdamW(learning_rate=args.lr)
    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    print(f"\n=== Starting Solo MLX QLoRA Training ({args.epochs} epochs x {len(dataset)} examples) ===")
    mx.reset_peak_memory()
    t_train = time.perf_counter()
    step = 0
    for epoch in range(1, args.epochs + 1):
        losses = []
        for idx, (x, y, mask, seq_len, _) in enumerate(dataset, start=1):
            step += 1
            t_step = time.perf_counter()
            loss, grads = loss_and_grad_fn(model, x, y, mask)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            loss_val = float(loss.item())
            losses.append(loss_val)
            print(
                f"  Epoch {epoch}/{args.epochs} | Step {step:02d} (ex {idx}, {seq_len} tok) | "
                f"loss={loss_val:.4f} | {time.perf_counter() - t_step:.2f}s",
                flush=True,
            )
        print(f"--- Epoch {epoch} avg loss: {sum(losses) / len(losses):.4f} ---", flush=True)

    total_train_s = time.perf_counter() - t_train
    peak_gib = mx.get_peak_memory() / 1024**3
    print(f"\nTraining finished in {total_train_s:.2f}s! | Peak Metal mem: {peak_gib:.2f} GiB")

    # Save ONLY the trainable LoRA adapter tensors (tiny!)
    adapter_dict = {k: v for k, v in tree_flatten(model.trainable_parameters())}
    mx.save_safetensors(str(args.save_path), adapter_dict)
    print(f"Saved MLX LoRA adapter ({len(adapter_dict)} tensors) -> {args.save_path}")

    print(f"\n=== AFTER Fine-Tuning (prompt: {first_q!r}) ===")
    after = eval_prompt(model, tokenizer, first_ex)
    print(f"  Model reply: {after}", flush=True)


if __name__ == "__main__":
    main()
