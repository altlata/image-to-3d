# Week 02: First successful GPU reconstruction

Status: 🟡 code done and tested on CPU with the fake model. The real TripoSR run on the GPU
(5 images → meshes, `week02.csv`) still has to be executed on the RTX 4090.

## Exit criteria

| Criterion | Status | Evidence |
|---|---|---|
| A new image produces a mesh through one documented command | 🟡 command and code ready | `docs/runbook/gpu_setup.md` §2 |
| ≥ 5 named examples saved with exact results | ⬜ needs GPU run | `outputs/week02/manifest.csv` + `docs/examples/week02.md` |
| Errors exit non-zero with a useful message, never a silent empty output | ✅ | `tests/unit/test_generate_cli.py` (corrupt, unsupported, missing, empty-mesh → exit 1; setup failure → exit 2) |

## Required artifacts

| Artifact | Status |
|---|---|
| `gpu_worker/generate_3d.py` | ✅ |
| `gpu_worker/models/adapter.py` | ✅ (`run_model(input_image, output_dir, config)`) |
| Output examples manifest | ✅ generated per run (`<output>/manifest.csv`); real one pending |
| `benchmarks/results/week02.csv` | ⬜ produced by the GPU run |

## What was built

**Model install, pinned.**
- TripoSR at commit `107cefd` goes into `third_party/` through `scripts/setup_gpu_worker.ps1` (Windows) or `.sh` (Linux).
- torch is `2.5.1+cu124`.
- Every other dependency is locked per platform in `requirements-gpu.<windows/linux>.lock.txt`, resolved for Python 3.11 with prebuilt wheels only.

**Adapter boundary.**
- `ModelAdapter` protocol with `load`, `generate`, `version_info` and `close`, plus a lazy registry.
- `TripoSRAdapter` mirrors upstream `run.py`: rembg, `resize_foreground(0.85)`, a 50% gray composite, the network, then marching cubes. Week 3 swaps the preprocessing for our own pipeline.
- `FakeAdapter` makes deterministic vertex-colored meshes with no torch, so CI exercises the whole path.
- Failures carry stable codes: `invalid_input`, `dependency_missing`, `model_load_failed`, `cuda_unavailable`, `cuda_oom`, `empty_mesh`, `export_failed`, `inference_failed`.

**CLI.**
- Flags: `--input` (files or folders), `--output`, `--seed`, `--device`, `--quality fast|default|high`, `--format glb|obj`, `--repeats`, `--results-csv`.
- Each image gets `mesh.glb`, `input_processed.png` and `meta.json` (config, timings, VRAM, mesh report, model commit).
- Exit codes: 0 means all images succeeded, 1 means some failed, 2 means setup failed.

**Mesh export and checks.**
- Export is atomic: write a temp file, fsync, then rename.
- Validation re-loads the written file. It checks for vertices and faces > 0, finite bounds, more than 0 bytes, and color present, and records a sha256.
- Meshes are rotated into glTF's +Y-up frame.
- If a watertight mesh comes out with inward winding, it is inverted and a warning is printed.

**Baseline instrumentation.**
- Separate stages: load, preprocessing, inference, mesh_extraction and export.
- CUDA is synchronized at each stage boundary, so asynchronous GPU work is attributed to the right stage.
- Peak allocated and reserved VRAM are recorded per image.
- Cold and warm runs are labelled separately. Load time appears only on the cold row and is never part of `end_to_end_ms`.
- GPU name, VRAM, CUDA and torch versions are recorded in every row.
- `benchmarks/scripts/summarize_runs.py` turns a CSV into a Markdown table with median and P95.

**Windows without a compiler.**
- `torchmcubes` (a C++/CUDA build) is replaced, when missing, by a scikit-image shim.

## Bugs caught by tests this week

1. **Inside-out meshes.** scikit-image's triangle winding is the reverse of what TripoSR's
   pipeline expects. The sphere test measured a signed volume of −0.18. The fix reverses faces in the
   shim, and the adapter now checks winding as well.
2. **Cold run mislabelled.** When the first file in a folder was corrupt, it used up the "cold"
   label and the real first GPU run was recorded as warm. The cold label now goes to the first call
   that actually reaches the model. A regression test covers it.

## Verification (dev container, CPU)

```
$ pytest -q                      → 30 passed (CI env: backend lock + gpu_worker/requirements-test.txt)
$ ruff check backend gpu_worker tests benchmarks → All checks passed!
$ python -m gpu_worker.generate_3d --input demo --output out --model fake --device cpu
[FAIL] broken: [invalid_input] cannot decode image broken.jpg: cannot identify image file
[ ok ] duck (cold) 20 ms  642 v / 1280 f -> out/duck/mesh.glb
[ ok ] mug (warm) 14 ms  642 v / 1280 f -> out/mug/mesh.glb
[ ok ] shoe (warm) 15 ms  642 v / 1280 f -> out/shoe/mesh.glb
[done] 3/4 images succeeded            (exit 1)
```

The fake model's timings say nothing about TripoSR. They only prove the plumbing works.

## To finish week 2 (on the RTX 4090)

1. `powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_worker.ps1`. This also closes the week-1 GPU check, so commit `docs/logs/gpu_check_*.json`.
2. Put at least 5 photos in `benchmarks/datasets/images/` (see the manifest shot list).
3. `.venv-gpu\Scripts\python -m gpu_worker.generate_3d --input benchmarks\datasets\images --output outputs\week02 --results-csv benchmarks\results\week02.csv`
4. `.venv-gpu\Scripts\python -m gpu_worker.generate_3d --input benchmarks\datasets\images --output outputs\week02-repeat --repeats 5 --results-csv benchmarks\results\week02.csv` (timing statistics)
5. Open 2–3 GLBs in Blender or a glTF viewer. Check orientation and colors, and screenshot them into `docs/weekly/assets/`.
6. Commit `week02.csv`, the screenshots and the summary table from `summarize_runs`. Meshes stay out of Git.

## Known limitations

- Output has vertex colors only, with no UV texture. Texture baking (TripoSR `--bake-texture` or SF3D) is a critical task before week 7.
- Preprocessing is upstream's. Week 3 replaces it and measures the effect (ablation).
- fp32 only. Mixed precision is evaluated in week 5.
- SF3D was not evaluated: the TripoSR path comes first, per the plan's "one backend after week 2" rule.
