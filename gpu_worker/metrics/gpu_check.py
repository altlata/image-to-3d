"""Week 1 GPU sanity check.

Verifies, from the runtime the worker will use:
  * nvidia-smi is present and lists a GPU (driver visible)
  * torch is installed and torch.cuda.is_available()
  * GPU name, total VRAM, CUDA runtime, cuDNN, driver version
  * a tiny matmul actually runs on the device

Writes a JSON report (default: docs/logs/gpu_check_<host>_<utc>.json) so the
result can be committed as week-1 evidence.

Usage:
    python -m gpu_worker.metrics.gpu_check [--out docs/logs] [--allow-cpu]

Exit code: 0 = GPU usable, 1 = no usable GPU (unless --allow-cpu), 2 = torch missing.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

NVIDIA_SMI_QUERY = "name,memory.total,driver_version,compute_cap"


def run_nvidia_smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"available": False, "error": "nvidia-smi not found on PATH"}
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        return {"available": False, "error": f"nvidia-smi failed: {exc}"}
    gpus = []
    for line in out.strip().splitlines():
        name, mem_mib, driver, cc = (part.strip() for part in line.split(","))
        gpus.append({"name": name, "memory_total_mib": int(float(mem_mib)),
                     "driver_version": driver, "compute_capability": cc})
    return {"available": bool(gpus), "gpus": gpus}


def run_torch_checks() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"installed": False, "error": "torch is not installed"}

    info: dict[str, Any] = {
        "installed": True,
        "torch_version": torch.__version__,
        "cuda_build": torch.version.cuda,  # CUDA version torch was compiled against
        "cuda_available": torch.cuda.is_available(),
    }
    if not info["cuda_available"]:
        return info

    info["cudnn_version"] = torch.backends.cudnn.version()
    info["device_count"] = torch.cuda.device_count()
    devices = []
    for idx in range(info["device_count"]):
        props = torch.cuda.get_device_properties(idx)
        devices.append({
            "index": idx,
            "name": props.name,
            "total_vram_mib": props.total_memory // (1024 * 1024),
            "compute_capability": f"{props.major}.{props.minor}",
            "multiprocessors": props.multi_processor_count,
        })
    info["devices"] = devices

    # Smoke test: a real kernel launch, timed with CUDA events (not CPU wall time).
    try:
        a = torch.randn(2048, 2048, device="cuda")
        b = torch.randn(2048, 2048, device="cuda")
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        (a @ b).sum().item()
        end.record()
        torch.cuda.synchronize()
        info["smoke_test"] = {
            "ok": True,
            "matmul_2048_ms": round(start.elapsed_time(end), 3),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() // (1024 * 1024),
        }
    except Exception as exc:  # noqa: BLE001 — report any CUDA failure verbatim
        info["smoke_test"] = {"ok": False, "error": repr(exc)}
    return info


def collect() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "in_container": Path("/.dockerenv").exists(),
        "nvidia_smi": run_nvidia_smi(),
        "torch": run_torch_checks(),
    }


def gpu_usable(report: dict[str, Any]) -> bool:
    torch_info = report["torch"]
    return bool(torch_info.get("cuda_available") and torch_info.get("smoke_test", {}).get("ok"))


def print_summary(report: dict[str, Any]) -> None:
    smi, t = report["nvidia_smi"], report["torch"]
    print(f"host:          {report['host']}  ({report['platform']})")
    print(f"nvidia-smi:    {'OK' if smi['available'] else 'MISSING'}"
          + ("" if smi["available"] else f"  - {smi.get('error')}"))
    for gpu in smi.get("gpus", []):
        print(f"  GPU:         {gpu['name']}  {gpu['memory_total_mib']} MiB  "
              f"driver {gpu['driver_version']}  sm_{gpu['compute_capability']}")
    if not t["installed"]:
        print("torch:         NOT INSTALLED")
        return
    print(f"torch:         {t['torch_version']}  (built for CUDA {t['cuda_build']})")
    print(f"cuda_available:{t['cuda_available']}")
    for dev in t.get("devices", []):
        print(f"  device {dev['index']}:    {dev['name']}  {dev['total_vram_mib']} MiB")
    if "smoke_test" in t:
        print(f"smoke test:    {t['smoke_test']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("docs/logs"),
                        help="directory for the JSON report")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="exit 0 even without a GPU (for CI / scaffolding)")
    args = parser.parse_args(argv)

    report = collect()
    print_summary(report)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = args.out / f"gpu_check_{report['host']}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report:        {path}")

    if not report["torch"]["installed"]:
        return 2
    if gpu_usable(report) or args.allow_cpu:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
