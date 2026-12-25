"""
Minimal Self-Improving Local AI Loop Skeleton
=============================================

Cycle:
  1. Route prompt inference -> mac-mini (MPS/MLX) -> amd-a8 (INT4) -> windows (INT4)
  2. Route code/tool execution -> windows -> amd-a8 -> mac-mini
  3. Capture (prompt, generated_code, stdout, stderr, returncode, passed) -> traces.jsonl
  4. Export passing traces -> approved_dataset.jsonl for LoRA fine-tuning on mac-mini
  5. `scp` the trained `.pt` adapter back -> attach in INT4 mode on Windows / amd-a8

Replace `generate_code()`'s subprocess command if you want to plug in MLX, Ollama,
llama.cpp, or another local model runner.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from router import discover_nodes, pick_node

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent / "generated_tools"
REGISTRY_PATH = TOOLS_DIR / "registry.json"
TRACES_PATH = Path(__file__).resolve().parent / "traces.jsonl"


def extract_python_block(text: str) -> str:
    """Pull the first fenced Python code block out of a model reply."""
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def _safe_tool_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_").lower()
    return cleaned or f"tool_{int(time.time())}"


def _register_tool(tool_name: str, tool_path: Path, prompt: str) -> None:
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    registry: dict[str, dict] = {}
    if REGISTRY_PATH.exists():
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    registry[tool_name] = {
        "file": str(tool_path.name),
        "description": prompt,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def generate_code(
    node: dict,
    prompt: str,
    adapter: str | None = None,
    max_new_tokens: int = 160,
    mode: str = "snippet",
    tool_name: str | None = None,
) -> str:
    """Run local generation on the chosen node and return raw text."""
    if mode == "tool":
        full_prompt = (
            f"Write ONLY a single self-contained Python tool file (```python ... ```) "
            f"named `{tool_name}` with a clear docstring, a `def run(**kwargs):` function, "
            f"and an `if __name__ == '__main__':` self-test that prints a short result.\n\n"
            f"Tool specification:\n{prompt}"
        )
    else:
        full_prompt = (
            "Write ONLY a single self-contained Python code block (```python ... ```) "
            f"that solves this task cleanly:\n\n{prompt}"
        )
    if node["id"] == "mac-mini":
        remote_cmd = (
            f"{node['python']} -u {node['project_dir']}/pytorch_mps_inference.py "
            f"--attn eager --greedy --max-new-tokens {max_new_tokens} "
            f"--prompt {json.dumps(full_prompt)}"
        )
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", f"{node['ssh_user']}@{node['host']}", remote_cmd],
            capture_output=True, text=True, check=True,
        )
        return res.stdout

    adapter_args = ["--lora-adapter", adapter, "--lora-mode", "attach", "--adapter-bits", "4"] if adapter else []
    if node["is_local"]:
        cmd = [
            sys.executable, "-u", str(ROOT / "quantized_inference.py"),
            "--bits", "4", "--greedy", "--max-new-tokens", str(max_new_tokens),
            "--prompt", full_prompt, *adapter_args,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return res.stdout

    remote_cmd = (
        f"{node['python']} -u {node['project_dir']}/quantized_inference.py "
        f"--bits 4 --greedy --max-new-tokens {max_new_tokens} "
        f"--prompt {json.dumps(full_prompt)}"
    )
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", f"{node['ssh_user']}@{node['host']}", remote_cmd],
        capture_output=True, text=True, check=True,
    )
    return res.stdout


def execute_python(code: str, save_to: Path | None = None, timeout_s: int = 30) -> dict:
    """Execute generated Python code (inline temp file or persistent tool module)."""
    cleanup = save_to is None
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        save_to.write_text(code, encoding="utf-8")
        run_path = save_to
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(code)
            run_path = Path(tmp.name)
    try:
        res = subprocess.run(
            [sys.executable, str(run_path)],
            capture_output=True, text=True, timeout=timeout_s,
        )
        return {
            "returncode": res.returncode,
            "stdout": res.stdout.strip(),
            "stderr": res.stderr.strip(),
            "passed": res.returncode == 0,
        }
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "stdout": "", "stderr": f"Timed out after {timeout_s}s", "passed": False}
    finally:
        if cleanup:
            run_path.unlink(missing_ok=True)


def export_approved_dataset(traces_path: Path, out_path: Path, fmt: str = "gemma4-tool") -> int:
    """
    Convert passing traces into JSONL records ready for LoRA fine-tuning on mac-mini.

    `fmt="gemma4-tool"` emits Gemma 4's native `tool_calls` + `tool_responses`
    assistant-message schema (avoiding OpenAI `role: "tool"`, which errors in
    Gemma 4's Jinja chat template!).
    `fmt="code"` emits simple `{prompt, completion}` pairs.
    """
    if not traces_path.exists():
        print(f"No traces found at {traces_path}")
        return 0
    written = 0
    with traces_path.open("r", encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
        for line in src:
            rec = json.loads(line)
            if not rec.get("passed"):
                continue
            call_name = f"create_and_run_{rec['tool_name']}" if rec.get("tool_name") else "execute_python"
            if fmt == "gemma4-tool":
                payload = {
                    "messages": [
                        {"role": "user", "content": rec["prompt"]},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": call_name,
                                        "arguments": {"code": rec["code"]},
                                    },
                                }
                            ],
                            "tool_responses": [
                                {
                                    "name": call_name,
                                    "response": {
                                        "returncode": rec["returncode"],
                                        "stdout": rec["stdout"],
                                    },
                                }
                            ],
                            "content": f"Ran `{call_name}` successfully.\n\nOutput:\n{rec['stdout'] or '(no stdout)'}",
                        },
                    ],
                    "infer_node": rec["infer_node"],
                    "timestamp": rec["timestamp"],
                }
            else:
                payload = {
                    "prompt": rec["prompt"],
                    "completion": f"```python\n{rec['code']}\n```",
                    "infer_node": rec["infer_node"],
                    "timestamp": rec["timestamp"],
                }
            dst.write(json.dumps(payload) + "\n")
            written += 1
    print(f"Exported {written} passing trace(s) ({fmt}) -> {out_path}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline-first local AI self-improvement loop.")
    parser.add_argument("--task", help="Task prompt or tool specification to generate and execute.")
    parser.add_argument("--mode", choices=("snippet", "tool"), default="snippet", help="tool=save reusable module under generated_tools/ and register it on pass.")
    parser.add_argument("--tool-name", default=None, help="Module name for --mode tool (e.g. csv_summary).")
    parser.add_argument("--priority", choices=("high", "low"), default="high")
    parser.add_argument("--adapter", default=None, help="Optional .pt LoRA adapter path for INT4 nodes.")
    parser.add_argument("--offline", action="store_true", help="Force pure local Windows offline mode.")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--export-dataset", type=Path, default=None, help="Export passing traces to JSONL.")
    parser.add_argument("--export-format", choices=("gemma4-tool", "code"), default="gemma4-tool")
    args = parser.parse_args()

    if args.export_dataset:
        export_approved_dataset(TRACES_PATH, args.export_dataset, fmt=args.export_format)
        return
    if not args.task:
        parser.error("Provide --task or --export-dataset.")

    nodes = discover_nodes(offline=args.offline)
    infer_node = pick_node(nodes, task="infer", priority=args.priority)
    tool_node = pick_node(nodes, task="tool")
    tool_name = _safe_tool_name(args.tool_name or args.task[:32]) if args.mode == "tool" else None
    save_to = (TOOLS_DIR / f"{tool_name}.py") if tool_name else None
    print(f"[Router] mode={args.mode} | infer={infer_node['id']} ({infer_node['link']}) | tool={tool_node['id']}")

    t0 = time.perf_counter()
    raw = generate_code(
        infer_node,
        args.task,
        adapter=args.adapter,
        max_new_tokens=args.max_new_tokens,
        mode=args.mode,
        tool_name=tool_name,
    )
    code = extract_python_block(raw)
    exec_result = execute_python(code, save_to=save_to)
    elapsed = time.perf_counter() - t0

    if tool_name and save_to is not None and exec_result["passed"]:
        _register_tool(tool_name, save_to, args.task)
        print(f"[Registered] {save_to} -> {REGISTRY_PATH}")

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": args.mode,
        "tool_name": tool_name,
        "prompt": args.task,
        "infer_node": infer_node["id"],
        "tool_node": tool_node["id"],
        "elapsed_s": round(elapsed, 2),
        "code": code,
        **exec_result,
    }
    with TRACES_PATH.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record) + "\n")

    print(f"[Result] passed={record['passed']} | rc={record['returncode']} | {elapsed:.1f}s")
    if record["stdout"]:
        print(f"STDOUT:\n{record['stdout']}")
    if record["stderr"]:
        print(f"STDERR:\n{record['stderr']}")
    print(f"[Logged] -> {TRACES_PATH}")


if __name__ == "__main__":
    main()
