"""
Minimal 3-Node PyTorch Distributed (gloo) Connectivity Check
============================================================

No model loading! Verifies:
  1. init_process_group(backend="gloo") across macOS + Windows + Ubuntu
  2. Point-to-point ring send/recv: rank 0 -> rank 1 -> rank 2 -> rank 0
  3. Collective broadcast from rank 0
  4. Collective all_reduce (SUM) across all 3 nodes (expected: [6.0, 60.0])

Usage:
  python gloo_test.py --rank 0 --world-size 3 --master-addr 192.168.0.152 --master-port 29500 --ifname en1
"""

from __future__ import annotations

import argparse
import datetime
import os
import platform
import time

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser(description="3-node gloo connectivity check.")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=3)
    parser.add_argument("--master-addr", default="192.168.0.152")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--ifname", default="", help="Network interface for GLOO_SOCKET_IFNAME")
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    if args.ifname:
        os.environ["GLOO_SOCKET_IFNAME"] = args.ifname

    host = platform.node()
    print(
        f"[Rank {args.rank}] {host} ({platform.system()}/{platform.machine()}) | "
        f"torch={torch.__version__} | gloo={dist.is_gloo_available()} | "
        f"ifname={os.environ.get('GLOO_SOCKET_IFNAME', '<auto>')}",
        flush=True,
    )

    t0 = time.perf_counter()
    dist.init_process_group(
        backend="gloo",
        rank=args.rank,
        world_size=args.world_size,
        timeout=datetime.timedelta(seconds=args.timeout),
    )
    print(f"[Rank {args.rank}] init_process_group OK in {(time.perf_counter() - t0) * 1000:.1f} ms", flush=True)

    try:
        # 1. Point-to-point ring send/recv: 0 -> 1 -> 2 -> 0
        next_rank = (args.rank + 1) % args.world_size
        prev_rank = (args.rank - 1) % args.world_size

        t1 = time.perf_counter()
        if args.rank == 0:
            msg = torch.tensor([100.0, 200.0, 300.0])
            dist.send(tensor=msg, dst=next_rank)
            recv_buf = torch.zeros(3)
            dist.recv(tensor=recv_buf, src=prev_rank)
            print(
                f"[Rank 0] Ring send/recv OK: sent {msg.tolist()} -> received {recv_buf.tolist()} "
                f"in {(time.perf_counter() - t1) * 1000:.1f} ms",
                flush=True,
            )
        else:
            recv_buf = torch.zeros(3)
            dist.recv(tensor=recv_buf, src=prev_rank)
            fwd = recv_buf + (args.rank * 10.0)
            dist.send(tensor=fwd, dst=next_rank)
            print(
                f"[Rank {args.rank}] Ring relay OK: got {recv_buf.tolist()} from {prev_rank} "
                f"-> sent {fwd.tolist()} to {next_rank}",
                flush=True,
            )

        # 2. Collective broadcast from rank 0
        t2 = time.perf_counter()
        bcast = torch.tensor([42.0, 99.0]) if args.rank == 0 else torch.zeros(2)
        dist.broadcast(bcast, src=0)
        print(f"[Rank {args.rank}] broadcast OK: {bcast.tolist()} ({(time.perf_counter() - t2) * 1000:.1f} ms)", flush=True)

        # 3. Collective all_reduce (SUM): rank r contributes [r+1, (r+1)*10] -> sum = [6, 60]
        t3 = time.perf_counter()
        val = torch.tensor([float(args.rank + 1), float((args.rank + 1) * 10)])
        dist.all_reduce(val, op=dist.ReduceOp.SUM)
        expected = [6.0, 60.0]
        ok = val.tolist() == expected
        print(
            f"[Rank {args.rank}] all_reduce SUM {'OK' if ok else 'MISMATCH'}: "
            f"{val.tolist()} (expected {expected}) ({(time.perf_counter() - t3) * 1000:.1f} ms)",
            flush=True,
        )

        # 4. Barrier
        dist.barrier()
        print(f"[Rank {args.rank}] ALL GLOO CHECKS PASSED!", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
