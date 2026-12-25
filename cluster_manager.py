"""
Adaptive Cluster Manager — Auto-Discover Nodes, Rebalance Shards & Fallback
===========================================================================

Probes every node in `cluster_config.json` in parallel, checks live free RAM
and model availability, and automatically selects the best execution plan:

  - 3 nodes online (`mac-mini` + `windows` + `amd-a8`):
      3-stage pipeline! Layers 15..34 are balanced proportionally to each
      worker's speed weight and capped by live free RAM (picking FP32 when
      RAM allows for the 82x-137x CPU speedup, else BF16).
  - 2 nodes online (`mac-mini` + 1 CPU node):
      2-stage pipeline! `mac-mini` runs Stage 0 (MPS) and the online worker
      runs layers 15..34 (FP32 if RAM allows, else BF16).
  - 2 CPU nodes online (`windows` + `amd-a8`, `mac-mini` offline):
      Falls back to single-node best CPU strategy (quantized INT4 on the
      node with the most available RAM, or full if >= 10.5 GiB free).
  - 1 node online:
      * `mac-mini`: Native MLX (BF16 if >= 10.5 GiB free, else INT4 ~56 tok/s!)
      * `windows` : `quantized_inference.py --bits 4` (~2.5 GiB RSS)
      * `amd-a8`  : `quantized_inference.py --bits 4/8` or full if >= 10.5 GiB free

Supports both `--mode infer` and `--mode train` (LoRA), plus `--plan-only` and
`--simulate-offline node1,node2` so you can test every fallback path safely!

Usage:
  python cluster_manager.py --mode infer --plan-only
  python cluster_manager.py --mode infer --plan-only --simulate-offline amd-a8
  python cluster_manager.py --mode infer --plan-only --simulate-offline mac-mini,amd-a8
  python cluster_manager.py --mode infer --max-new-tokens 64 --greedy
  python cluster_manager.py --mode train --epochs 4 --lr 5e-4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil

CONFIG_PATH = Path(__file__).parent / "cluster_config.json"


# --- 1. Live Cluster Discovery (Ethernet-first -> Wi-Fi fallback!) ---

def _active_local_ipv4s() -> set[str]:
    ips: set[str] = set()
    stats = psutil.net_if_stats()
    for ifname, addrs in psutil.net_if_addrs().items():
        if ifname in stats and not stats[ifname].isup:
            continue
        for addr in addrs:
            if addr.family == socket.AF_INET:
                ips.add(addr.address)
    return ips


def _tcp_port_open(host: str, port: int = 22, timeout_s: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _node_candidates(node: dict) -> list[tuple[str, str]]:
    """Return ordered `(link_label, host)` pairs: LAN first, then known Wi-Fi IPs & mDNS."""
    cands: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(label: str, host: str | None) -> None:
        if host and host not in seen:
            cands.append((label, host))
            seen.add(host)

    _add("LAN", node.get("lan_host"))
    for wh in node.get("wifi_hosts") or []:
        label = "mDNS" if wh.endswith(".local") else "Wi-Fi"
        _add(label, wh)
    _add("Wi-Fi", node.get("wifi_host"))
    if not cands:
        _add("default", node.get("host"))
    return cands


def _resolve_ipv4(host: str, timeout_s: float = 1.0) -> str | None:
    """Resolve hostname (including *.local mDNS) to an IPv4 string, or None."""
    try:
        ip = socket.gethostbyname(host)
        return ip
    except OSError:
        return None


def _subnet24(ip: str) -> str:
    parts = ip.split(".")
    return ".".join(parts[:3]) if len(parts) == 4 else ""


def probe_local(node: dict) -> dict:
    mem = psutil.virtual_memory()
    model_file = Path(node["model_dir"]) / "model.safetensors"
    active_ips = _active_local_ipv4s()
    lan_ip = node.get("lan_host")

    chosen_link = "local"
    chosen_host = node.get("host") or node.get("wifi_host") or "127.0.0.1"
    # Prefer a known LAN/Wi-Fi IP that is active on this machine right now
    for label, ip in _node_candidates(node):
        if ip in active_ips:
            chosen_link, chosen_host = label, ip
            break
    else:
        # Unknown network (e.g. new hotspot/hotel Wi-Fi): pick any non-loopback, non-LAN IPv4
        non_lan = sorted(ip for ip in active_ips if not ip.startswith(("127.", "169.254.")) and ip != lan_ip)
        if non_lan:
            chosen_link, chosen_host = "Wi-Fi", non_lan[0]

    return {
        **node,
        "host": chosen_host,
        "active_ips": sorted(active_ips),
        "ssh": None,
        "link": chosen_link,
        "online": True,
        "total_ram_gib": round(mem.total / 1024**3, 2),
        "free_ram_gib": round(mem.available / 1024**3, 2),
        "model_ok": model_file.exists(),
        "error": None,
    }


def probe_remote(node: dict, timeout_s: int = 5) -> dict:
    # Single compact Python snippet that works identically on macOS and Linux.
    py_code = (
        "import json, os, shutil; "
        "from pathlib import Path; "
        "m = Path(os.path.expanduser(MODEL_DIR)) / 'model.safetensors'; "
        "ps = os.popen('vm_stat').read() if os.uname().sysname == 'Darwin' else ''; "
        "free_b = 0; total_b = 0; "
        "exec("
        "\"if ps:\\n"
        "  import subprocess\\n"
        "  total_b = int(subprocess.check_output(['sysctl','-n','hw.memsize']).strip())\\n"
        "  pg = int(ps.split('page size of ')[1].split(' ')[0])\\n"
        "  def gv(k):\\n"
        "    for line in ps.splitlines():\\n"
        "      if line.startswith(k): return int(line.split(':')[1].strip().rstrip('.'))\\n"
        "    return 0\\n"
        "  free_b = (gv('Pages free') + gv('Pages inactive') + gv('Pages speculative') + gv('Pages purgeable')) * pg\\n"
        "else:\\n"
        "  info = {l.split(':')[0]: int(l.split(':')[1].split()[0])*1024 for l in open('/proc/meminfo') if len(l.split())>=2}\\n"
        "  total_b = info.get('MemTotal', 0)\\n"
        "  free_b = info.get('MemAvailable', info.get('MemFree', 0))\\n\""
        "); "
        "print(json.dumps({'total': round(total_b/1024**3, 2), 'free': round(free_b/1024**3, 2), 'model_ok': m.exists()}))"
    ).replace("MODEL_DIR", repr(node["model_dir"]))

    remote_cmd = f"{node['python']} -c {shlex.quote(py_code)}"
    ssh_user = node.get("ssh_user")
    last_err = "no reachable address"

    for label, raw_host in _node_candidates(node):
        ip = _resolve_ipv4(raw_host) or raw_host
        # Fast TCP port-22 pre-check so an unplugged LAN cable falls back in <=1s!
        if not _tcp_port_open(ip, 22, timeout_s=1.0):
            last_err = f"{label} ({raw_host}): unreachable"
            continue
        ssh_target = f"{ssh_user}@{ip}" if ssh_user else (node.get("ssh") or ip)
        try:
            res = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout_s}", ssh_target, remote_cmd],
                capture_output=True,
                text=True,
                timeout=timeout_s + 8,
            )
            if res.returncode != 0:
                raise RuntimeError((res.stderr or res.stdout).strip().splitlines()[-1] if (res.stderr or res.stdout).strip() else f"exit {res.returncode}")
            data = json.loads(res.stdout.strip().splitlines()[-1])
            return {
                **node,
                "host": ip,
                "ssh": ssh_target,
                "link": label,
                "online": True,
                "total_ram_gib": data["total"],
                "free_ram_gib": data["free"],
                "model_ok": bool(data["model_ok"]),
                "error": None,
            }
        except Exception as exc:
            last_err = f"{label} ({raw_host}): {str(exc)[:80]}"

    return {
        **node,
        "host": node.get("wifi_host") or node.get("lan_host") or node.get("host", ""),
        "ssh": node.get("ssh"),
        "link": "-",
        "online": False,
        "total_ram_gib": 0.0,
        "free_ram_gib": 0.0,
        "model_ok": False,
        "error": last_err,
    }


def discover_cluster(cfg: dict, simulate_offline: set[str]) -> list[dict]:
    nodes = cfg["nodes"]
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        futures = {}
        for node in nodes:
            if node["id"] in simulate_offline:
                results.append({
                    **node,
                    "online": False,
                    "total_ram_gib": 0.0,
                    "free_ram_gib": 0.0,
                    "model_ok": False,
                    "error": "simulated offline",
                })
                continue
            fn = probe_local if node["is_local"] else probe_remote
            futures[pool.submit(fn, node)] = node
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    order = {n["id"]: i for i, n in enumerate(nodes)}
    results.sort(key=lambda r: order[r["id"]])
    return results


def print_cluster_table(statuses: list[dict]) -> None:
    print("\n=== Cluster Discovery ===")
    print(f"{'Node':<10} {'Status':<9} {'Link':<7} {'Backend':<10} {'Free / Total RAM':<18} {'Model':<7} {'Address / Notes'}")
    print("-" * 88)
    for s in statuses:
        status = "ONLINE" if s["online"] else "OFFLINE"
        link = s.get("link", "-") if s["online"] else "-"
        ram = f"{s['free_ram_gib']:.2f} / {s['total_ram_gib']:.2f} GiB" if s["online"] else "-"
        model = "OK" if s["model_ok"] else ("MISS" if s["online"] else "-")
        notes = s["error"] or s["host"]
        print(f"{s['id']:<10} {status:<9} {link:<7} {s['backend']:<10} {ram:<18} {model:<7} {notes}")


# --- 2. Adaptive Shard & Fallback Planner ---

def choose_worker_dtype(free_ram_gib: float, n_layers: int, layer_bf16_gib: float, margin: float) -> str | None:
    """Pick float32 (82x-137x faster on CPU!) if free RAM allows, else bfloat16."""
    usable = free_ram_gib - margin
    if usable >= n_layers * layer_bf16_gib * 2.0 + 0.35:
        return "float32"
    if usable >= n_layers * layer_bf16_gib + 0.35:
        return "bfloat16"
    return None


def allocate_layers_across_workers(
    workers: list[dict],
    start_layer: int,
    total_layers: int,
    layer_bf16_gib: float,
    margin: float,
) -> list[dict]:
    """
    Split stateless layers `[start_layer, total_layers)` across online CPU workers
    proportional to `speed_weight`, respecting each node's live free RAM budget.
    """
    remaining_layers = total_layers - start_layer
    total_weight = sum(w["speed_weight"] for w in workers)
    # Initial proportional split (min 1 layer per worker)
    counts = [max(1, round(remaining_layers * (w["speed_weight"] / total_weight))) for w in workers]
    # Adjust sum to match exact `remaining_layers`
    while sum(counts) > remaining_layers:
        idx = max(range(len(counts)), key=lambda i: counts[i])
        if counts[idx] > 1:
            counts[idx] -= 1
    while sum(counts) < remaining_layers:
        idx = max(range(len(workers)), key=lambda i: workers[i]["speed_weight"])
        counts[idx] += 1

    # Respect per-node RAM limits, preferring hardware float32 (82x-137x faster on CPU!)
    # over emulated bfloat16 whenever another worker has headroom.
    for _ in range(remaining_layers):
        moved = False
        for i, w in enumerate(workers):
            usable_fp32_cap = int(max(0, (w["free_ram_gib"] - margin - 0.35) // (layer_bf16_gib * 2.0)))
            if counts[i] > usable_fp32_cap:
                donor = max(
                    (
                        j for j in range(len(workers))
                        if j != i and counts[j] + 1 <= int(max(0, (workers[j]["free_ram_gib"] - margin - 0.35) // (layer_bf16_gib * 2.0)))
                    ),
                    key=lambda j: workers[j]["speed_weight"],
                    default=None,
                )
                if donor is not None:
                    counts[i] -= 1
                    counts[donor] += 1
                    moved = True
        if not moved:
            break

    # Secondary pass: if a node still exceeds even BF16 RAM cap, shift overflow away.
    for _ in range(remaining_layers):
        moved = False
        for i, w in enumerate(workers):
            usable_bf16_cap = int(max(0, (w["free_ram_gib"] - margin - 0.35) // layer_bf16_gib))
            if counts[i] > usable_bf16_cap:
                donor = max(
                    (
                        j for j in range(len(workers))
                        if j != i and counts[j] + 1 <= int(max(0, (workers[j]["free_ram_gib"] - margin - 0.35) // layer_bf16_gib))
                    ),
                    key=lambda j: workers[j]["speed_weight"],
                    default=None,
                )
                if donor is not None:
                    counts[i] -= 1
                    counts[donor] += 1
                    moved = True
        if not moved:
            break

    plan = []
    cursor = start_layer
    for w, count in zip(workers, counts):
        if count <= 0:
            continue
        dtype = choose_worker_dtype(w["free_ram_gib"], count, layer_bf16_gib, margin)
        if dtype is None:
            return []  # Cannot safely fit even in BF16
        est_gib = count * layer_bf16_gib * (2.0 if dtype == "float32" else 1.0) + 0.35
        plan.append({
            "node": w,
            "start": cursor,
            "end": cursor + count,
            "dtype": dtype,
            "est_ram_gib": round(est_gib, 2),
        })
        cursor += count
    return plan


def build_execution_plan(cfg: dict, statuses: list[dict], mode: str) -> dict:
    ready = [s for s in statuses if s["online"] and s["model_ok"]]
    if not ready:
        return {"strategy": "none", "reason": "No online nodes have the model file available."}

    mac = next((s for s in ready if s["id"] == "mac-mini"), None)
    cpu_workers = [s for s in ready if s["id"] != "mac-mini"]
    first_shared = cfg["first_kv_shared_layer"]
    total_layers = cfg["num_layers"]
    layer_gib = cfg["layer_bf16_gib"]
    margin = cfg["ram_safety_margin_gib"]

    # Case A: Mac mini is online AND at least 1 CPU worker is online -> Distributed pipeline!
    if mac and cpu_workers and mac["free_ram_gib"] >= 7.0:
        # Align each worker to the coordinator's (`mac-mini`) active /24 subnet when possible.
        # On a new hotspot/Wi-Fi, this automatically picks the local machine's IP on that subnet!
        coord_subnet = _subnet24(mac.get("host", ""))
        coord_link = mac.get("link")
        aligned_workers = []
        for w in cpu_workers:
            w_subnet = _subnet24(w.get("host", ""))
            if coord_subnet and w_subnet != coord_subnet:
                # Local node: inspect all active IPv4s for a match on the coordinator's /24
                match_ip = next(
                    (ip for ip in w.get("active_ips", []) if _subnet24(ip) == coord_subnet),
                    None,
                )
                if match_ip:
                    aligned_workers.append({**w, "host": match_ip, "link": coord_link or "Wi-Fi"})
                    continue
                # Remote node: check any configured wifi_hosts matching the coordinator's /24
                match_cfg = next(
                    (ip for ip in (w.get("wifi_hosts") or []) if _subnet24(ip) == coord_subnet),
                    None,
                )
                if match_cfg:
                    aligned_workers.append({**w, "host": match_cfg, "link": "Wi-Fi"})
                    continue
                if coord_link in ("Wi-Fi", "mDNS") and w.get("link") == "LAN" and w.get("wifi_host"):
                    aligned_workers.append({**w, "host": w["wifi_host"], "link": "Wi-Fi"})
                    continue
            aligned_workers.append(w)
        worker_plan = allocate_layers_across_workers(aligned_workers, first_shared, total_layers, layer_gib, margin)
        if worker_plan:
            return {
                "strategy": "distributed_pipeline",
                "mode": mode,
                "coordinator": mac,
                "workers": worker_plan,
                "reason": (
                    f"{1 + len(worker_plan)} nodes online -> "
                    f"rebalanced {1 + len(worker_plan)}-stage pipeline "
                    f"(MPS stage 0 + {len(worker_plan)} CPU worker(s))."
                ),
            }

    # Case B: Only Mac mini is online (or CPU workers lack RAM) -> Native MLX (infer) or PyTorch MPS!
    if mac:
        if mode == "infer":
            q_bits = 0 if mac["free_ram_gib"] >= 10.5 else 4
            return {
                "strategy": "single_mlx",
                "mode": mode,
                "node": mac,
                "quantize_bits": q_bits,
                "reason": (
                    f"Only mac-mini usable -> native MLX "
                    f"({'BF16 ~17 tok/s' if q_bits == 0 else 'INT4 ~56 tok/s (RAM-saving)'})."
                ),
            }
        return {
            "strategy": "single_mps_train_hint",
            "mode": mode,
            "node": mac,
            "reason": "Only mac-mini usable -> single-node MPS/MLX LoRA is recommended instead of multi-node pipeline.",
        }

    # Case C: Mac mini is offline (1 or 2 CPU nodes online) -> Smart single-node quantization fallback!
    best_cpu = max(cpu_workers, key=lambda n: n["free_ram_gib"])
    if mode == "train":
        return {
            "strategy": "unavailable_for_train",
            "mode": mode,
            "node": best_cpu,
            "reason": (
                "mac-mini is offline. Full BF16 LoRA training without MPS requires ~10+ GiB RAM "
                f"(best available: {best_cpu['id']} with {best_cpu['free_ram_gib']:.2f} GiB free). "
                "Power on mac-mini for 2/3-node LoRA training."
            ),
        }

    bits = 8 if best_cpu["free_ram_gib"] >= 5.5 else 4
    return {
        "strategy": "single_quantized_cpu",
        "mode": mode,
        "node": best_cpu,
        "quantize_bits": bits,
        "reason": (
            f"mac-mini offline ({len(cpu_workers)} CPU node(s) online) -> automatic fallback to "
            f"quantized INT{bits} + disk-backed PLE on {best_cpu['id']} "
            f"({best_cpu['free_ram_gib']:.2f} GiB free RAM)."
        ),
    }


def print_plan(plan: dict) -> None:
    print(f"\n=== Auto-Selected Execution Plan ({plan['strategy']}) ===")
    print(f"Reason: {plan['reason']}")
    if plan["strategy"] == "distributed_pipeline":
        c = plan["coordinator"]
        print(f"  Stage 0 ({c['id']:<8}, MPS BF16): layers [0, 15) + embeddings + lm_head")
        for i, wp in enumerate(plan["workers"], start=1):
            w = wp["node"]
            print(
                f"  Stage {i} ({w['id']:<8}, {w.get('link', '-')} {w['host']}, CPU {wp['dtype']:<8}): "
                f"layers [{wp['start']}, {wp['end']}) ({wp['end'] - wp['start']} layers, ~{wp['est_ram_gib']:.2f} GiB)"
            )
    elif plan["strategy"] == "single_mlx":
        q = plan["quantize_bits"]
        print(f"  Node: {plan['node']['id']} | Script: mlx_inference.py | quantize_bits={q}")
    elif plan["strategy"] == "single_quantized_cpu":
        print(f"  Node: {plan['node']['id']} | Script: quantized_inference.py | bits={plan['quantize_bits']}")


# --- 3. Execution Launcher ---

def wait_for_port(host: str, port: int, proc: subprocess.Popen | None = None, timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Worker process for {host}:{port} exited early with code {proc.returncode}.")
        try:
            with socket.create_connection((host, port), timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"Worker {host}:{port} did not become ready within {timeout_s}s.")


def launch_plan(plan: dict, args: argparse.Namespace) -> int:
    strat = plan["strategy"]
    if strat in ("none", "unavailable_for_train", "single_mps_train_hint"):
        return 1

    if strat == "single_mlx":
        node = plan["node"]
        cmd = (
            f"{node['python']} -u {node['project_dir']}/mlx_inference.py "
            f"--quantize-bits {plan['quantize_bits']} --max-tokens {args.max_new_tokens} "
            f"--temp {0.0 if args.greedy else 0.7}"
        )
        print(f"\n>>> Launching: ssh {node['ssh']} '{cmd}'\n", flush=True)
        return subprocess.call(["ssh", "-o", "BatchMode=yes", node["ssh"], cmd])

    if strat == "single_quantized_cpu":
        node = plan["node"]
        script_args = [
            "-u", "quantized_inference.py",
            "--bits", str(plan["quantize_bits"]),
            "--max-new-tokens", str(args.max_new_tokens),
        ]
        if args.greedy:
            script_args.append("--greedy")
        if node["is_local"]:
            cmd = [node["python"], *script_args]
            print(f"\n>>> Launching local fallback: {' '.join(cmd)}\n", flush=True)
            return subprocess.call(cmd, cwd=node["project_dir"])
        remote_cmd = f"{node['python']} -u {node['project_dir']}/quantized_inference.py --bits {plan['quantize_bits']} --max-new-tokens {args.max_new_tokens}" + (" --greedy" if args.greedy else "")
        print(f"\n>>> Launching remote fallback: ssh {node['ssh']} '{remote_cmd}'\n", flush=True)
        return subprocess.call(["ssh", "-o", "BatchMode=yes", node["ssh"], remote_cmd])

    # Distributed pipeline (`infer` or `train`)
    mode = plan["mode"]
    worker_script = "lora_worker.py" if mode == "train" else "distributed_worker.py"
    coord_script = "lora_coordinator.py" if mode == "train" else "distributed_coordinator.py"

    worker_procs = []
    worker_logs = []
    worker_specs = []
    try:
        print(f"\n=== Starting {len(plan['workers'])} Worker(s) ===")
        for wp in plan["workers"]:
            w = wp["node"]
            port = w["port"]
            worker_specs.append(f"{w['host']}:{port}:{wp['start']}:{wp['end']}")
            extra = f"--lr {args.lr}" if mode == "train" else ""
            if w["is_local"]:
                cmd = [
                    sys.executable, "-u", worker_script,
                    "--start-layer", str(wp["start"]),
                    "--end-layer", str(wp["end"]),
                    "--port", str(port),
                    "--dtype", wp["dtype"],
                ]
                if mode == "train":
                    cmd.extend(["--lr", str(args.lr)])
                log_path = Path(w["project_dir"]) / f".worker_{w['id']}.log"
                log_fp = open(log_path, "w", encoding="utf-8")
                worker_logs.append((w["id"], log_path, log_fp))
                env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}
                print(f"  Starting local worker {w['id']}:{port} (layers {wp['start']}..{wp['end']-1}, {wp['dtype']})", flush=True)
                proc = subprocess.Popen(cmd, cwd=w["project_dir"], stdout=log_fp, stderr=subprocess.STDOUT, env=env)
            else:
                remote_cmd = (
                    f"{w['python']} -u {w['project_dir']}/{worker_script} "
                    f"--start-layer {wp['start']} --end-layer {wp['end']} "
                    f"--port {port} --dtype {wp['dtype']} {extra}"
                )
                print(f"  Starting remote worker {w['id']}:{port} (layers {wp['start']}..{wp['end']-1}, {wp['dtype']})", flush=True)
                proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", w["ssh"], remote_cmd])
            worker_procs.append(proc)

        for wp, proc in zip(plan["workers"], worker_procs):
            w = wp["node"]
            check_host = "127.0.0.1" if w["is_local"] else w["host"]
            try:
                wait_for_port(check_host, w["port"], proc=proc, timeout_s=120)
            except Exception:
                for wid, lp, lfp in worker_logs:
                    if wid == w["id"]:
                        lfp.flush()
                        print(f"\n--- {wid} worker log ---\n{lp.read_text(encoding='utf-8', errors='replace')}\n---", flush=True)
                raise
            print(f"  Worker {w['id']}:{w['port']} is READY.", flush=True)

        coord = plan["coordinator"]
        workers_arg = " ".join(worker_specs)
        if mode == "train":
            ckpt_arg = f"--checkpoint-path {args.checkpoint_path}"
            resume_arg = f"--resume-from {args.checkpoint_path}" if getattr(args, "_resuming", False) else ""
            coord_cmd = (
                f"{coord['python']} -u {coord['project_dir']}/{coord_script} "
                f"--workers {workers_arg} --epochs {args.epochs} --lr {args.lr} "
                f"{ckpt_arg} {resume_arg} --shutdown-workers"
            )
        else:
            coord_cmd = (
                f"{coord['python']} -u {coord['project_dir']}/{coord_script} "
                f"--workers {workers_arg} --max-new-tokens {args.max_new_tokens} "
                f"{'--greedy' if args.greedy else ''} --shutdown-workers"
            )
        print(f"\n>>> Launching coordinator on {coord['id']}:\n  {coord_cmd}\n", flush=True)
        return subprocess.call(["ssh", "-o", "BatchMode=yes", coord["ssh"], coord_cmd])
    finally:
        for proc in worker_procs:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
        for _, _, lfp in worker_logs:
            lfp.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster-aware auto-sharding launcher for Gemma 4.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--mode", choices=("infer", "train"), default="infer")
    parser.add_argument("--plan-only", action="store_true", help="Discover cluster & print plan without launching.")
    parser.add_argument("--simulate-offline", default="", help="Comma-separated node IDs to pretend are offline.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--checkpoint-path", default="lora_checkpoint.pt", help="Unified checkpoint path for elastic resume.")
    parser.add_argument("--max-failovers", type=int, default=3, help="Max mid-run re-shard/resume attempts when a worker dies.")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sim_off = {x.strip() for x in args.simulate_offline.split(",") if x.strip()}
    args._resuming = False

    for attempt in range(args.max_failovers + 1):
        statuses = discover_cluster(cfg, sim_off)
        print_cluster_table(statuses)

        plan = build_execution_plan(cfg, statuses, args.mode)
        print_plan(plan)

        if args.plan_only:
            return

        rc = launch_plan(plan, args)
        if rc == 42 and args.mode == "train" and attempt < args.max_failovers:
            print(
                f"\n[Elastic Failover] Attempt {attempt + 1}/{args.max_failovers}: "
                "coordinator exited with code 42 (worker lost). Re-discovering cluster & resuming from checkpoint...",
                flush=True,
            )
            args._resuming = True
            time.sleep(2.0)
            continue
        sys.exit(rc)


if __name__ == "__main__":
    main()
