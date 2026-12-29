# Local, Quantized & Distributed Gemma 4 Experiments

Educational Python scripts for experimenting with local **Gemma 4 E2B IT** inference, weight-only quantization, heterogeneous multi-node pipeline parallelism, distributed LoRA fine-tuning, and native tool calling.

## Files

- **`inference_guide.py`** — Step-by-step walkthrough of Hugging Face / PyTorch inference (config inspection, chat templates, tokenization, generation). Defaults to low-RAM dry-run mode; pass `--run` to load weights.
- **`quantized_inference.py`** — Low-memory single-machine CPU inference using streaming INT4/INT8 weight-only quantization (with post-matmul scaling) and direct `seek()`/`read()` disk-backed Per-Layer Embeddings (cuts active RAM from `9.54 GiB` BF16 to `~2.42 GiB`).
- **`distributed_worker.py`** / **`distributed_coordinator.py`** — Heterogeneous pipeline-parallel inference over length-prefixed TCP sockets (Stage 0 on macOS MPS with KV cache; stateless workers on Windows/Linux CPU leveraging Gemma 4's KV-sharing boundary at layer 15).
- **`cluster_manager.py`** — Probes nodes in `cluster_config.json`, auto-balances layers based on live free RAM and CPU speed weights (preferring hardware `float32` on CPU workers), and falls back automatically for 2-node or 1-node setups.
- **`cluster_config.example.json`** — Template node configuration. Copy to `cluster_config.json` and fill in your IPs, SSH aliases, and paths.
- **`lora_worker.py`** / **`lora_coordinator.py`** — End-to-end 3-node pipeline-parallel LoRA fine-tuning with gradient propagation across `shared_kv_states`. Supports `--dataset path/to/file.jsonl` for custom datasets.
- **`tool_calling_agent.py`** — Native Gemma 4 tool-calling loop executing local Python tools (`get_system_stats`, `calculate`, `list_workspace_files`, `get_local_time`, `get_cluster_node_info`) with inference on Mac MLX.
- **`tool_calling_dataset.jsonl`** — Sample tool-calling dataset using Gemma 4's native `tool_calls` + `tool_responses` schema.
- **`gloo_test.py`** — Minimal 3-node `torch.distributed` (`gloo`) connectivity diagnostic.
- **`mps_lora_train.py`** — Solo PyTorch MPS BF16 LoRA fine-tuning on `mac-mini` (`~0.67s/step`, `12.04s` for 6 epochs), saving a portable `mps_lora_adapter.pt` that `quantized_inference.py --lora-adapter` can INT4-quantize and attach on CPU nodes.
- **`build_openvino.py`** / **`run_openvino.py`** — Export a local (or merged fine-tuned) Gemma 4 model into a fused OpenVINO INT4/INT8 IR (`4.36 GiB` INT4) using a helper `.venv_ov_export` (keeping `.venv` at `torch 2.16` / `transformers 5.27`), then run fast fused SIMD inference via `openvino_genai.VLMPipeline` (**`8.60 tok/s`** on Windows CPU — **28.7× faster** than pure-PyTorch `quantized_inference.py`).
- **`local_loop_template/`** — Copy-paste starter template (`router.py`, `self_improve_loop.py`, `README.md`) for an offline-first, self-improving local coding/tool-calling loop exporting Gemma 4 native `tool_calls` + `tool_responses` JSONL.
- **`BENCHMARKS.md`** — Full 4-network × 4-topology distributed matrix plus single-node, cross-node adapter, and OpenVINO INT4 CPU benchmarks.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Linux:   .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Copy `cluster_config.example.json` to `cluster_config.json` and adjust your node details before running `cluster_manager.py`:

```bash
python cluster_manager.py --mode infer --plan-only
python cluster_manager.py --mode infer --greedy --max-new-tokens 64
```

## Fast Local CPU Inference (OpenVINO INT4)

```powershell
# One-time runtime install into main .venv (does not touch torch/transformers)
.\.venv\Scripts\pip.exe install openvino-genai

# One-time helper venv for exporting local/merged models (optimum-intel pins torch<2.16, transformers<5.16)
python -m venv .venv_ov_export
.\.venv_ov_export\Scripts\pip.exe install "optimum-intel[openvino]" nncf --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -u build_openvino.py --weight-format int4

# Run fast fused INT4 inference (~8.60 tok/s on Windows Ryzen 5 CPU, 3.20 GiB peak RSS)
.\.venv\Scripts\python.exe -u run_openvino.py --device CPU --max-new-tokens 128 --prompt "Explain quantization for local AI models in 2 short sentences."
```

*Git sync verified across Windows, macOS (`mac-mini`), and Ubuntu (`amd-a8`).*
