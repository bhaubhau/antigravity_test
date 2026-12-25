# Local Self-Improving AI Loop Template

Copy this folder into any new project (`FastAPI`, `Playwright`, `pandas`, `HTML/React`, or mobile PWA) to run a **100% local, zero-cloud, self-improving cycle**:

```
Prompt (Windows)
  -> Route inference: mac-mini (MPS/MLX) -> amd-a8 (INT4) -> windows (offline INT4)
  -> Execute & verify tool/code locally: windows -> amd-a8 -> mac-mini
  -> Append verified trace to traces.jsonl (with stdout/stderr/passed flag)
  -> Filter passing traces -> fine-tune LoRA on mac-mini (`mps_lora_train.py`)
  -> `scp` adapter (.pt) back -> INT4 attach on Windows / amd-a8 -> Repeat!
```

## Quick Start

```powershell
# 1. Check live cluster routing (works offline with 0, 1, 2, or 3 nodes)
python router.py

# 2. Run one Generate -> Execute -> Log cycle (inline snippet)
python self_improve_loop.py --task "Write a pandas script that prints column sums"

# 2b. Let the local model GENERATE a reusable tool module, run its self-test, and register it
python self_improve_loop.py --mode tool --tool-name csv_summary --task "Summarize row count and numeric sums of a pandas DataFrame"

# 3. Run in offline travel mode (no SSH probes, pure local Windows INT4)
python self_improve_loop.py --offline --task "Create a FastAPI /health endpoint"

# 4. Export passing traces in Gemma 4 native tool-call chat template format
python self_improve_loop.py --export-dataset approved_dataset.jsonl --export-format gemma4-tool

# (Optional: plain prompt/completion format)
python self_improve_loop.py --export-dataset approved_code.jsonl --export-format code

# 5. Copy dataset to mac-mini (or push via Git), fine-tune LoRA, and pull the .pt adapter back
scp local_loop_template\approved_dataset.jsonl mac-mini:~/Documents/git/antigravity_test/
ssh mac-mini "cd ~/Documents/git/antigravity_test && ~/Documents/git/antigravity_test/.venv/bin/python -u mps_lora_train.py --epochs 6 --lr 5e-4 --out mps_lora_adapter.pt"
scp mac-mini:~/Documents/git/antigravity_test/mps_lora_adapter.pt .
```

## Recommended Starter Projects

1. **Self-Healing Playwright Generator** (`FastAPI` + `Playwright` + `HTML`) — verify via `pytest`.
2. **Offline `pandas` Analyst** (`FastAPI` + `pandas` + `HTML/React`) — verify via zero exception + non-empty result.
3. **UI Component Studio** (`HTML/React` + `Playwright`) — verify via zero browser console errors + screenshot.
4. **FastAPI Endpoint Builder** (`FastAPI` + `httpx` / `TestClient`) — verify via schema + test pass.
5. **Mobile Prompt Queue PWA** (`FastAPI` + mobile HTML) — queue high-priority prompts to `mac-mini` and low-priority jobs to `amd-a8`.
