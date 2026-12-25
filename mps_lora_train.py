"""
Solo PyTorch MPS LoRA Fine-Tuning — Gemma 4 E2B IT (Mac mini M2)
=================================================================

Trains full-model LoRA adapters (`q_proj`, `o_proj`, `gate_proj`, `up_proj`,
`down_proj`, `r=8`, `alpha=16.0`) on Apple Metal/MPS using the exact same
"Project Nebula" dataset as the 3-node distributed benchmarks.

Saves a single portable adapter checkpoint (`mps_lora_adapter.pt`) containing:
  - `scaling`: alpha / r
  - `rank`, `alpha`, `targets`
  - `state_dict`: { "model.layers.<i...>.lora_A": Tensor, "...lora_B": Tensor }

This adapter can then be `scp`'d to Windows and loaded onto the INT4/INT8
quantized model with `quantized_inference.py --lora-adapter mps_lora_adapter.pt`.

Usage:
  python mps_lora_train.py --epochs 6 --lr 5e-4 --out mps_lora_adapter.pt
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForMultimodalLM, AutoProcessor, GenerationConfig

DEFAULT_MODEL_PATH = Path.home() / "Documents/git/downloaded_models/gemma-4-e2b-it"
DEFAULT_LORA_TARGETS = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        device = base.weight.device
        # Keep trainable LoRA weights in FP32 for clean AdamW updates.
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B) * self.scaling
        return (out.to(torch.float32) + delta).to(out.dtype)


def inject_lora(model: nn.Module, targets: tuple[str, ...], r: int, alpha: float) -> list[str]:
    injected: list[str] = []
    # Only target the text decoder layers (`layers.<idx>.*`).
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if ".layers." not in name or not name.endswith(targets):
            continue
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(mod, r=r, alpha=alpha))
        injected.append(name)
    return injected


def build_example_tensors(processor, prompt: str, answer: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_msgs = [{"role": "user", "content": prompt}]
    full_msgs = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    p_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    f_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
    p_ids = processor.tokenizer(p_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    f_ids = processor.tokenizer(f_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    labels = f_ids.clone()
    labels[:, : p_ids.shape[1]] = -100
    return f_ids.to(device), labels.to(device)


def greedy_reply(model, processor, gen_config, prompt: str, device: torch.device, max_new_tokens: int = 32) -> str:
    msgs = [{"role": "user", "content": prompt}]
    inputs = processor.apply_chat_template(
        msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=gen_config.eos_token_id,
            pad_token_id=gen_config.pad_token_id,
        )
    return processor.decode(out[0][in_len:], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Solo PyTorch MPS LoRA fine-tuning for Gemma 4 E2B IT.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--out", type=Path, default=Path("mps_lora_adapter.pt"))
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print(f"=== Loading {args.model_path.name} on {device} (BF16, attn=eager) ===", flush=True)
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_path)
    gen_config = GenerationConfig.from_pretrained(args.model_path)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    injected = inject_lora(model, DEFAULT_LORA_TARGETS, r=args.rank, alpha=args.alpha)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    load_s = time.perf_counter() - t0
    print(f"Loaded & injected LoRA into {len(injected)} layers in {load_s:.2f}s | trainable={n_params:,} params (FP32)", flush=True)
    if device.type == "mps":
        print(f"MPS allocated: {torch.mps.current_allocated_memory() / 1024**3:.2f} GiB", flush=True)

    print(f"\n=== BEFORE Fine-Tuning (prompt: {TEST_PROMPT!r}) ===", flush=True)
    print(f"  Model reply: {greedy_reply(model, processor, gen_config, TEST_PROMPT, device)}", flush=True)

    examples = [build_example_tensors(processor, p, a, device) for p, a in TRAINING_EXAMPLES]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    print(f"\n=== Starting Solo MPS LoRA Training ({args.epochs} epochs x {len(examples)} examples) ===", flush=True)
    t_train = time.perf_counter()
    step = 0
    step_times: list[float] = []
    for epoch in range(1, args.epochs + 1):
        losses: list[float] = []
        for idx, (input_ids, labels) in enumerate(examples, start=1):
            step += 1
            ts = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            optimizer.step()
            if device.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - ts
            step_times.append(dt)
            losses.append(float(loss.detach()))
            print(
                f"  Epoch {epoch}/{args.epochs} | Step {step:02d} (ex {idx}, {input_ids.shape[1]} tok) "
                f"| loss={losses[-1]:.4f} | grad_norm={gnorm:.3f} | {dt:.2f}s",
                flush=True,
            )
        print(f"--- Epoch {epoch} avg loss: {sum(losses)/len(losses):.4f} ---", flush=True)

    train_s = time.perf_counter() - t_train
    avg_step = sum(step_times) / len(step_times)
    print(f"\nTraining finished in {train_s:.2f}s (avg {avg_step:.2f}s/step, range {min(step_times):.2f}-{max(step_times):.2f}s)!", flush=True)
    if device.type == "mps":
        print(f"MPS driver allocated: {torch.mps.driver_allocated_memory() / 1024**3:.2f} GiB", flush=True)

    # Save portable adapter state dict normalized to `model.layers.<idx>...`
    state_dict: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            norm = name.replace("model.language_model.", "model.", 1)
            state_dict[f"{norm}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
            state_dict[f"{norm}.lora_B"] = mod.lora_B.detach().cpu().contiguous()

    payload = {
        "rank": args.rank,
        "alpha": args.alpha,
        "scaling": args.alpha / args.rank,
        "targets": list(DEFAULT_LORA_TARGETS),
        "state_dict": state_dict,
    }
    torch.save(payload, args.out)
    print(f"Saved portable LoRA adapter ({len(state_dict)} tensors, {args.out.stat().st_size / 1024**2:.2f} MiB) -> {args.out}", flush=True)

    print(f"\n=== AFTER Fine-Tuning (prompt: {TEST_PROMPT!r}) ===", flush=True)
    print(f"  Model reply: {greedy_reply(model, processor, gen_config, TEST_PROMPT, device)}", flush=True)


if __name__ == "__main__":
    main()
