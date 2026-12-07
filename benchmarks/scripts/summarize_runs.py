"""Summarize a runs CSV (from gpu_worker.generate_3d) into a Markdown table.

    python -m benchmarks.scripts.summarize_runs benchmarks/results/week02.csv [--run-id ID]

Cold and warm runs are reported separately; model load time is reported on its own and
never mixed into inference numbers. P95 is only shown when there are >= 5 samples.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

STAGES = ["preprocessing_ms", "inference_ms", "mesh_extraction_ms", "export_ms", "end_to_end_ms",
          "peak_memory_allocated_mb", "peak_memory_reserved_mb"]


def _floats(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key) not in ("", None, "None")]


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


def _fmt(values: list[float]) -> str:
    if not values:
        return "—"
    med = statistics.median(values)
    text = f"{med:,.0f}"
    if len(values) >= 5:
        text += f" / {_p95(values):,.0f}"
    return text


def summarize(rows: list[dict]) -> str:
    ok = [r for r in rows if r["success"] == "True"]
    failed = [r for r in rows if r["success"] != "True"]
    first = rows[0]
    lines = [
        (f"**Model** {first['model']} @ `{(first['model_commit'] or '')[:7]}` · **GPU** {first['gpu_name']}"
        f" ({first['vram_gb']} GB) · **torch** {first['torch_version']} / CUDA {first['cuda_version']}"
        f" · **preset** {first['preset']} (mc {first['mc_resolution']})"),
        "",
        f"Runs: {len(rows)} · succeeded: {len(ok)} · failed: {len(failed)}",
    ]
    load = _floats(rows, "load_ms")
    if load:
        lines.append(f"Model load (once per process): {_fmt(load)} ms")
    lines += ["", "Median (/ P95 when n ≥ 5)", "",
              "| Run type | n | " + " | ".join(s.replace("_ms", " ms").replace("_mb", " MiB")
                                            .replace("_", " ") for s in STAGES) + " |",
              "|---|---|" + "---|" * len(STAGES)]
    for run_type in ("cold", "warm"):
        subset = [r for r in ok if r["run_type"] == run_type]
        if subset:
            lines.append(f"| {run_type} | {len(subset)} | "
                         + " | ".join(_fmt(_floats(subset, s)) for s in STAGES) + " |")
    if failed:
        lines += ["", "Failures:", ""]
        lines += [f"- `{r['image_id']}`: {r['error_code']}" for r in failed]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", type=Path)
    p.add_argument("--run-id", help="only this run (default: the latest run_id in the file)")
    args = p.parse_args(argv)
    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("no rows", file=sys.stderr)
        return 1
    run_id = args.run_id or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == run_id]
    print(f"Run `{run_id}`\n")
    print(summarize(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
