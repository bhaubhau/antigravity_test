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

*Git sync verified across Windows, macOS (`mac-mini`), and Ubuntu (`amd-a8`).*
