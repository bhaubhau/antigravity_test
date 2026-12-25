"""
Priority-Based Local Cluster Router
===================================

Implements the exact priority order for offline-first local AI workflows:
  - Inference (high priority) : mac-mini (MPS/MLX) -> windows (INT4) -> amd-a8 (INT4)
  - Inference (low priority)  : mac-mini -> amd-a8 (INT4) -> windows (INT4)
  - Fine-tuning (LoRA)        : mac-mini (MPS BF16) -> windows (rare INT4 fallback)
  - Tool / code execution     : windows (highest) -> amd-a8 (medium) -> mac-mini (lowest)

Network discovery order per remote node:
  Static Ethernet LAN -> Bhavik -> MORE_BSNL -> vivo V29 hotspot -> mDNS (*.local)
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "cluster_config.json"


def _tcp_open(host: str, port: int = 22, timeout_s: float = 0.8) -> bool:
    try:
        ip = socket.gethostbyname(host)
        with socket.create_connection((ip, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def discover_nodes(config_path: Path = DEFAULT_CONFIG, offline: bool = False) -> dict[str, dict]:
    """Return `{node_id: {online, host, link, ...}}` for every node."""
    if offline or not config_path.exists():
        return {
            "windows": {"id": "windows", "online": True, "is_local": True, "host": "127.0.0.1", "link": "offline"},
            "mac-mini": {"id": "mac-mini", "online": False, "is_local": False, "host": None, "link": "-"},
            "amd-a8": {"id": "amd-a8", "online": False, "is_local": False, "host": None, "link": "-"},
        }

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    found: dict[str, dict] = {}
    for node in cfg["nodes"]:
        if node.get("is_local"):
            found[node["id"]] = {**node, "online": True, "host": node.get("lan_host") or "127.0.0.1", "link": "local"}
            continue

        candidates: list[tuple[str, str]] = []
        if node.get("lan_host"):
            candidates.append(("LAN", node["lan_host"]))
        for wh in node.get("wifi_hosts") or []:
            candidates.append(("mDNS" if wh.endswith(".local") else "Wi-Fi", wh))
        if node.get("wifi_host") and node["wifi_host"] not in [c[1] for c in candidates]:
            candidates.append(("Wi-Fi", node["wifi_host"]))

        matched = None
        for label, host in candidates:
            if _tcp_open(host, 22, timeout_s=0.8):
                matched = (label, host)
                break

        if matched:
            found[node["id"]] = {**node, "online": True, "link": matched[0], "host": matched[1]}
        else:
            found[node["id"]] = {**node, "online": False, "link": "-", "host": None}
    return found


def pick_node(nodes: dict[str, dict], task: str = "infer", priority: str = "high") -> dict:
    """
    Choose the best online node for `task` in {"infer", "train", "tool"}.
    `priority` in {"high", "low"} matters for inference routing.
    """
    if task == "infer":
        order = ("mac-mini", "windows", "amd-a8") if priority == "high" else ("mac-mini", "amd-a8", "windows")
    elif task == "train":
        order = ("mac-mini", "windows")
    elif task == "tool":
        order = ("windows", "amd-a8", "mac-mini")
    else:
        raise ValueError(f"Unknown task: {task}")

    for nid in order:
        if nodes.get(nid, {}).get("online"):
            return nodes[nid]
    return nodes["windows"]


if __name__ == "__main__":
    nodes = discover_nodes()
    print("=== Node Availability ===")
    for nid, info in nodes.items():
        status = "ONLINE" if info["online"] else "OFFLINE"
        print(f"  {nid:<10} {status:<8} {info['link']:<7} {info.get('host') or '-'}")
    print("\n=== Routing Decisions ===")
    print("  infer (high) :", pick_node(nodes, "infer", "high")["id"])
    print("  infer (low)  :", pick_node(nodes, "infer", "low")["id"])
    print("  train (LoRA) :", pick_node(nodes, "train")["id"])
    print("  tool exec    :", pick_node(nodes, "tool")["id"])
