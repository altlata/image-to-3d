# GPU worker setup and first reconstruction

Tested target: Windows 11 or Linux, NVIDIA GPU with ≥ 8 GB VRAM (developed against an RTX 4090),
recent NVIDIA driver (≥ 550 for CUDA 12.4 wheels), Git, and Python 3.11 (the script can fetch it
through `uv`).

## 1. One-time setup

```powershell
# Windows (PowerShell, from the repo root)
powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_worker.ps1
```

```bash
# Linux
scripts/setup_gpu_worker.sh
```

What it does:

| Step | Detail |
|---|---|
| venv | `.venv-gpu` with Python 3.11 (git-ignored) |
| torch | `torch==2.5.1` from the CUDA 12.4 index |
| deps | `gpu_worker/requirements-gpu.<windows/linux>.lock.txt`: exact versions, all prebuilt wheels |
| model code | TripoSR cloned into `third_party/TripoSR` (git-ignored), checked out at `107cefd` |
| check | `python -m gpu_worker.metrics.gpu_check` → `docs/logs/gpu_check_*.json` |

**No compiler needed.** TripoSR imports `torchmcubes`, which has to be built from source with
CMake, a C++ compiler and the CUDA toolkit. The worker registers a scikit-image replacement when
`torchmcubes` is missing (`gpu_worker/models/mcubes_shim.py`, covered by tests for vertex order
and outward normals). The CLI prints which backend it used: `marching_cubes=scikit-image shim`.

## 2. First reconstruction

```powershell
.venv-gpu\Scripts\python -m gpu_worker.generate_3d `
    --input benchmarks\datasets\images `
    --output outputs\week02 `
    --results-csv benchmarks\results\week02.csv
```

The first run downloads the TripoSR weights (`stabilityai/TripoSR`, ~1.7 GB) and the DINO config
from Hugging Face, plus the rembg U²-Net model (~170 MB). After that it works offline.

Expected console output (one line per image):

```
[load] model=triposr device=cuda preset=default mc_resolution=256
[load] 9123 ms  gpu=NVIDIA GeForce RTX 4090  model_commit=107cefd…  marching_cubes=scikit-image shim
[ ok ] v1-01 (cold) 2410 ms  51234 v / 102468 f  peak=5980/6400 MiB -> outputs\week02\v1-01\mesh.glb
[ ok ] v1-02 (warm)  980 ms  ...
[done] 5/5 images succeeded; rows -> benchmarks\results\week02.csv; manifest -> outputs\week02\manifest.csv
```

(The numbers above only show the format. Real values come from your run.)

Useful flags:

| Flag | Use |
|---|---|
| `--quality fast\|default\|high` | marching-cubes grid 128 / 256 / 384 |
| `--repeats 5` | timing statistics per image (first run cold, rest warm) |
| `--segmentation auto\|alpha\|rembg\|border\|none` | foreground segmentation (default `auto`: alpha if present, else rembg) |
| `--empty-mask error\|full_frame` | what to do when no object is found (default: fail with `no_foreground`) |
| `--max-file-mb`, `--min-edge-px` | input limits (default 10 MB, 256 px) |
| `--format obj` | OBJ instead of GLB |
| `--model fake --device cpu` | pipeline check without GPU/weights |
| `--model-id <dir>` | load weights from a local folder (offline) |

## 3. Summarize and inspect

```powershell
.venv-gpu\Scripts\python -m benchmarks.scripts.summarize_runs benchmarks\results\week02.csv
```

Open `outputs\week02\<id>\mesh.glb` in Blender (File → Import → glTF 2.0) or drag it into
https://gltf-viewer.donmccurdy.com. Check that the object is upright (+Y up), facing the
camera, and colored (vertex colors).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `error: [cuda_unavailable]` | torch is the CPU build. Rerun the torch step with the cu124 index; check `nvidia-smi`. |
| `error: [dependency_missing] TripoSR source not found` | Run the setup script, or set `TRIPOSR_PATH` to a TripoSR checkout. |
| `[cuda_oom]` | Use `--quality fast`. Close other GPU apps (games, browsers with hardware acceleration). |
| Mesh looks inside-out/dark | Shouldn't happen: the adapter fixes inward winding and warns. Report the image. |
| Hugging Face download fails | `huggingface-cli login`, or download `config.yaml` + `model.ckpt` to a folder and pass `--model-id <folder>`. |
| `[no_foreground]` | Segmentation found no object. Use a plainer background, or a pre-cut PNG (alpha is used automatically). |
| `[empty_mesh]` | The model produced no geometry. Check `preprocessed.png` in the output folder: is the object there? |
