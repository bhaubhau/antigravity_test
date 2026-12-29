"""
Build / Export a Fused OpenVINO IR Model (INT4 or INT8) — Gemma 4 E2B IT
========================================================================

Converts either:
  1. Your local Hugging Face model (including a locally fine-tuned & merged
     checkpoint!) into a fused OpenVINO IR directory using `optimum-cli`, OR
  2. Downloads Intel's official pre-converted `OpenVINO/gemma-4-E2B-it-int4-ov`
     directly from Hugging Face for instant testing without needing `optimum-intel`.

Why INT4 is usually FASTER than INT8 on CPU token generation:
  - Single-token decoding (batch=1) is memory-bandwidth bound, not compute bound.
  - INT4 moves half the bytes per token from RAM to CPU cache compared to INT8.
  - With fused SIMD kernels (OpenVINO), unpacking INT4 in registers is nearly free,
    so INT4 typically beats INT8 on both tok/s AND RAM footprint.

Note on preserving your main `.venv`:
  `optimum-intel` pins `torch<2.16` and `transformers<5.16`. To avoid downgrading
  your main `.venv`, install `optimum-intel` in a separate `.venv_ov_export` when
  exporting locally:
      python -m venv .venv_ov_export
      .venv_ov_export\\Scripts\\pip install "optimum-intel[openvino]" nncf
      python build_openvino.py --model-path <path> --weight-format int4 --out gemma4-e2b-ov-int4

Usage:
  # Fast test: download official pre-converted INT4 IR (~2-3 GiB)
  python build_openvino.py --download-official --out C:\\Users\\...\\downloaded_models\\gemma-4-e2b-it-int4-ov

  # Export your own local or merged fine-tuned model (int4 or int8)
  python build_openvino.py --model-path <local_dir> --weight-format int4 --out <out_dir>
  python build_openvino.py --model-path <local_dir> --weight-format int8 --out <out_dir>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL_PATH = Path.home() / "downloaded_models" / "gemma-4-e2b-it"
DEFAULT_OUT_DIR = Path.home() / "downloaded_models" / "gemma-4-e2b-it-int4-ov"
OFFICIAL_OV_REPO = "OpenVINO/gemma-4-E2B-it-int4-ov"


def download_official(repo_id: str, out_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading pre-converted OpenVINO IR: {repo_id} -> {out_dir}")
    snapshot_download(repo_id=repo_id, local_dir=str(out_dir))
    print(f"Done! Run inference with:\n  python run_openvino.py --model-dir \"{out_dir}\"")


def export_local(model_path: Path, out_dir: Path, weight_format: str, export_cli: str | None, task: str) -> None:
    cli = export_cli or shutil.which("optimum-cli")
    if cli is None:
        candidate = Path(".venv_ov_export") / "Scripts" / "optimum-cli.exe"
        if candidate.exists():
            cli = str(candidate)
    if cli is None:
        sys.exit(
            "ERROR: `optimum-cli` not found.\n"
            "To avoid downgrading torch/transformers in your main `.venv`, install it in a helper env:\n"
            "  python -m venv .venv_ov_export\n"
            "  .venv_ov_export\\Scripts\\pip install \"optimum-intel[openvino]\" nncf\n"
            "Or pass --download-official to grab OpenVINO/gemma-4-E2B-it-int4-ov directly."
        )

    cmd = [
        cli, "export", "openvino",
        "--model", str(model_path),
        "--task", task,
        "--weight-format", weight_format,
        str(out_dir),
    ]
    print(f"Running: {' '.join(cmd)}")
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)
    print(f"Exported OpenVINO {weight_format.upper()} IR -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or download a fused OpenVINO IR model for Gemma 4.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Local HF model dir (or merged fine-tune).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output OpenVINO IR directory.")
    parser.add_argument("--weight-format", choices=("int4", "int8", "fp16"), default="int4")
    parser.add_argument("--task", default="image-text-to-text", help="Optimum export task (Gemma 4 requires image-text-to-text).")
    parser.add_argument("--download-official", action="store_true", help=f"Download {OFFICIAL_OV_REPO} instead of exporting locally.")
    parser.add_argument("--repo-id", default=OFFICIAL_OV_REPO)
    parser.add_argument("--export-cli", default=None, help="Explicit path to optimum-cli executable.")
    args = parser.parse_args()

    if args.download_official:
        download_official(args.repo_id, args.out)
    else:
        export_local(args.model_path, args.out, args.weight_format, args.export_cli, args.task)


if __name__ == "__main__":
    main()
