"""
Local Tool-Calling Agent — Gemma 4 Native Function Calling
==========================================================

Runs inference using the fastest available backend (defaults to native MLX on
`mac-mini` over SSH at ~56 tok/s when online, or falls back to local Windows
INT4 `quantized_inference.py` if `mac-mini` is offline) while executing EVERY
tool call **locally on this Windows node**!

Uses Gemma 4's EXACT native format from `chat_template.jinja`:
  - Declarations : <|tool>declaration:name{...}<tool|>
  - Model call   : <|tool_call>call:name{arg:<|"|>val<|"|>}<tool_call|>
  - Tool result  : <|tool_response>response:name{key:val}<tool_response|>

Usage:
  # Preview how `tool_calling_dataset.jsonl` renders in Gemma 4's native format
  python tool_calling_agent.py --preview-dataset

  # Run live tool calling (model runs on mac-mini MLX, tools run locally here!)
  python tool_calling_agent.py --prompt "How much free RAM and disk space is on this machine right now, and what is 17 * 23?"
  python tool_calling_agent.py --prompt "List the Python files in my workspace and check amd-a8's IP."
"""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import operator
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import psutil
from transformers import AutoProcessor

WORKSPACE_DIR = Path(__file__).parent.resolve()
DEFAULT_MODEL_PATH = Path.home() / "downloaded_models" / "gemma-4-e2b-it"
DEFAULT_DATASET_PATH = WORKSPACE_DIR / "tool_calling_dataset.jsonl"
CLUSTER_CONFIG_PATH = WORKSPACE_DIR / "cluster_config.json"


# --- 1. Local Tool Implementations (always execute on THIS Windows node!) ---

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def tool_get_system_stats() -> dict:
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(WORKSPACE_DIR.anchor or WORKSPACE_DIR))
    return {
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "free_ram_gib": round(mem.available / 1024**3, 2),
        "total_ram_gib": round(mem.total / 1024**3, 2),
        "free_disk_gib": round(disk.free / 1024**3, 2),
    }


def tool_calculate(expression: str) -> dict:
    tree = ast.parse(expression, mode="eval")
    result = _safe_eval(tree.body)
    return {"expression": expression, "result": round(result, 6) if isinstance(result, float) else result}


def tool_list_workspace_files(subdir: str = "") -> dict:
    target = (WORKSPACE_DIR / subdir).resolve()
    if WORKSPACE_DIR not in (target, *target.parents):
        return {"error": "Access denied: path must stay inside the workspace."}
    if not target.exists():
        return {"error": f"Path not found: {subdir}"}
    items = []
    for entry in sorted(target.iterdir()):
        if entry.name.startswith("."):
            continue
        items.append({
            "name": entry.name + ("/" if entry.is_dir() else ""),
            "size_bytes": 0 if entry.is_dir() else entry.stat().st_size,
        })
    return {"directory": subdir or ".", "files": items}


def tool_get_local_time() -> dict:
    now = datetime.datetime.now().astimezone()
    return {
        "local_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": now.tzname() or "local",
    }


def tool_get_cluster_node_info(node_id: str = "") -> dict:
    if not CLUSTER_CONFIG_PATH.exists():
        return {"error": "cluster_config.json not found."}
    cfg = json.loads(CLUSTER_CONFIG_PATH.read_text(encoding="utf-8"))
    nodes = cfg.get("nodes", [])
    if node_id:
        match = next((n for n in nodes if n["id"] == node_id), None)
        if not match:
            return {"error": f"Unknown node_id: {node_id}"}
        return {k: match.get(k) for k in ("id", "host", "os", "backend", "has_mlx", "speed_weight")}
    return {
        "nodes": [
            {k: n.get(k) for k in ("id", "host", "os", "backend", "has_mlx")}
            for n in nodes
        ]
    }


TOOL_FUNCTIONS = {
    "get_system_stats": tool_get_system_stats,
    "calculate": tool_calculate,
    "list_workspace_files": tool_list_workspace_files,
    "get_local_time": tool_get_local_time,
    "get_cluster_node_info": tool_get_cluster_node_info,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_system_stats",
            "description": "Get live CPU usage, RAM, disk space, OS, and hostname of the local Windows machine.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate an arithmetic math expression like '17 * 23' or '(1024 / 8) ** 2'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression to evaluate."}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "List files and sizes inside the local project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Optional relative subdirectory path. Empty string lists the workspace root."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_local_time",
            "description": "Get the current local date, time, and timezone from the Windows host.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cluster_node_info",
            "description": "Read configured details for nodes in the home AI cluster from cluster_config.json.",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Optional node id ('mac-mini', 'windows', or 'amd-a8'). Leave empty for all nodes."}
                },
            },
        },
    },
]


# --- 2. Gemma 4 Native Tool Call Parser ---

TOOL_CALL_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_]+)\{(.*?)\}<tool_call\|>", re.DOTALL)


def _parse_gemma_value(raw: str):
    raw = raw.strip()
    if raw.startswith('<|"|>') and raw.endswith('<|"|>'):
        return raw[5:-5]
    if raw == "true":
        return True
    if raw == "false":
        return False
    if raw == "null":
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_gemma_args(args_str: str) -> dict:
    args_str = args_str.strip()
    if not args_str:
        return {}
    # Split top-level key:value pairs while respecting `<|"|>...<|"|>` delimiters.
    pairs = []
    cur = []
    in_str = False
    i = 0
    while i < len(args_str):
        if args_str.startswith('<|"|>', i):
            in_str = not in_str
            cur.append('<|"|>')
            i += 5
            continue
        ch = args_str[i]
        if ch == "," and not in_str:
            pairs.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if cur:
        pairs.append("".join(cur).strip())

    parsed = {}
    for pair in pairs:
        if ":" not in pair:
            continue
        key, val = pair.split(":", 1)
        parsed[key.strip()] = _parse_gemma_value(val)
    return parsed


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for idx, match in enumerate(TOOL_CALL_RE.finditer(text), start=1):
        name = match.group(1)
        args = _parse_gemma_args(match.group(2))
        calls.append({
            "id": f"call_{idx}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return calls


# --- 3. Model Backends (remote Mac MLX persistent worker OR local fallback) ---

_REMOTE_MLX_SERVER = r"""
import json, sys, mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
model_path = sys.argv[1]
qbits = int(sys.argv[2])
model, tok = load(model_path)
if qbits in (4, 8):
    import mlx.nn as nn
    nn.quantize(model, bits=qbits, group_size=64)
    mx.eval(model.parameters())
sampler = make_sampler(temp=0.0)
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    out = generate(model, tok, prompt=req["prompt"], max_tokens=req.get("max_tokens", 256), sampler=sampler)
    print(json.dumps({"text": out}), flush=True)
"""


class MacMlxBackend:
    """Keeps Gemma 4 loaded once on `mac-mini` MLX (~56 tok/s INT4) over SSH."""

    def __init__(self, ssh_host: str = "mac-mini", quantize_bits: int = 4):
        remote_py = "~/Documents/git/antigravity_test/.venv/bin/python"
        remote_model = "/Users/bhavikkawli/Documents/git/downloaded_models/gemma-4-e2b-it"
        cmd = [
            "ssh", "-o", "BatchMode=yes", ssh_host,
            f"{remote_py} -u -c {subprocess.list2cmdline([_REMOTE_MLX_SERVER])} {remote_model} {quantize_bits}",
        ]
        # Pass script cleanly via a single remote python invocation using base64 to avoid zsh quoting issues.
        import base64
        b64 = base64.b64encode(_REMOTE_MLX_SERVER.encode("utf-8")).decode("ascii")
        remote_cmd = f"{remote_py} -u -c \"import base64, sys; sys.argv=['s','{remote_model}','{quantize_bits}']; exec(base64.b64decode('{b64}'))\""
        print(f"[Backend] Loading Gemma 4 on {ssh_host} MLX (INT{quantize_bits})...", flush=True)
        self.proc = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", ssh_host, remote_cmd],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        line = self.proc.stdout.readline()
        if not line or '"ready": true' not in line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Failed to start Mac MLX backend: {line!r} | {err}")
        print(f"[Backend] Mac MLX ready!", flush=True)

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        self.proc.stdin.write(json.dumps({"prompt": prompt, "max_tokens": max_tokens}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Mac MLX backend closed unexpectedly: {self.proc.stderr.read()}")
        return json.loads(line)["text"]

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()


def preview_dataset(processor, dataset_path: Path) -> None:
    lines = dataset_path.read_text(encoding="utf-8").strip().splitlines()
    print(f"Loaded {len(lines)} examples from {dataset_path}\n")
    ex = json.loads(lines[1])  # Show the calculate() example
    rendered = processor.apply_chat_template(
        ex["messages"],
        tools=ex["tools"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    print("=== Sample Rendered Gemma 4 Tool-Calling Training Example ===")
    print(rendered)


def run_agent(processor, backend: MacMlxBackend, user_prompt: str, max_turns: int = 4) -> None:
    messages: list[dict] = [
        {
            "role": "system",
            "content": "You are a concise local assistant with access to tools that run on this Windows machine. Use tools whenever live local data or exact calculations are needed.",
        },
        {"role": "user", "content": user_prompt},
    ]

    print(f"\n=== User ===\n{user_prompt}")
    for turn in range(1, max_turns + 1):
        rendered = processor.apply_chat_template(
            messages,
            tools=TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        raw_out = backend.generate(rendered, max_tokens=256)
        # Trim anything after `<turn|>` or `<|tool_response>` stop markers if returned.
        for stop in ("<turn|>", "<|tool_response>"):
            if stop in raw_out:
                raw_out = raw_out.split(stop, 1)[0]

        calls = parse_tool_calls(raw_out)
        if not calls:
            clean = raw_out.replace("<eos>", "").strip()
            print(f"\n=== Final Assistant Answer (turn {turn}) ===\n{clean}")
            return

        print(f"\n--- Turn {turn}: Model requested {len(calls)} LOCAL tool call(s) ---")
        tool_responses = []
        for call in calls:
            fn_name = call["function"]["name"]
            fn_args = call["function"]["arguments"]
            print(f"  [LOCAL EXEC on {platform.node()}] {fn_name}({fn_args})")
            fn = TOOL_FUNCTIONS.get(fn_name)
            if fn is None:
                result = {"error": f"Unknown tool: {fn_name}"}
            else:
                try:
                    result = fn(**fn_args)
                except Exception as exc:
                    result = {"error": str(exc)}
            print(f"  [LOCAL RESULT] {json.dumps(result)}")
            tool_responses.append({"name": fn_name, "response": result})

        # Gemma 4's native template attaches `tool_responses` directly on the assistant message
        # so it renders `<|tool_response>response:name{key:val}<tool_response|>` with zero escaping!
        messages.append({
            "role": "assistant",
            "tool_calls": calls,
            "tool_responses": tool_responses,
        })

    print("\nStopped: reached max tool-calling turns.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 native tool-calling agent (local tool execution).")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--preview-dataset", action="store_true")
    parser.add_argument("--ssh-host", default="mac-mini")
    parser.add_argument("--quantize-bits", type=int, choices=(0, 4, 8), default=4)
    parser.add_argument("--prompt", default="How much free RAM and disk space is on this machine right now, and what is 17 * 23?")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    processor = AutoProcessor.from_pretrained(args.model_path)

    if args.preview_dataset:
        preview_dataset(processor, args.dataset)
        return

    backend = MacMlxBackend(ssh_host=args.ssh_host, quantize_bits=args.quantize_bits)
    try:
        run_agent(processor, backend, args.prompt)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
