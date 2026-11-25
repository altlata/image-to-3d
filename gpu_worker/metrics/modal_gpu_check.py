"""Run the week-1 GPU check on a Modal cloud GPU.

    pip install modal && modal setup          # one-time
    modal run gpu_worker/metrics/modal_gpu_check.py [--gpu T4]

The JSON report is printed and saved locally under docs/logs/ so it can be
committed as evidence alongside local runs.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu124")
    .add_local_python_source("gpu_worker")
)
app = modal.App("image-to-3d-gpu-check", image=image)


@app.function(gpu="T4", timeout=300)
def check() -> dict:
    from gpu_worker.metrics.gpu_check import collect

    return collect()


@app.local_entrypoint()
def main(gpu: str = "T4") -> None:
    report = check.with_options(gpu=gpu).remote()
    out = Path("docs/logs")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"gpu_check_modal-{gpu.lower()}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved {path}")
