# Benchmarks

- `datasets/` — manifests only; images are git-ignored (`datasets/images/`). Record source and license for every image.
- `scripts/` — profiling and evaluation scripts.
- `results/` — one CSV per milestone (`week02.csv`, `week05.csv`, `final.csv`) following `runs_schema.csv`.

Summarize a results file: `python -m benchmarks.scripts.summarize_runs benchmarks/results/week02.csv`.

Method: see the plan, section 5 (cold vs warm, CUDA events, constant settings across comparisons).
