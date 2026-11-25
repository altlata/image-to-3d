# Hardware / software compatibility sheet

Fill this from the JSON reports in `docs/logs/`. One column per environment that was actually tested.
Do not fill a value that wasn't measured.

| Item | Dev (no GPU, verified) | Target GPU (to verify) |
|---|---|---|
| Where | Linux dev container | Modal (T4 / A10G / L4) or local CUDA host |
| Date verified | 2026-11-24 | |
| GPU | none (`nvidia-smi` not found, check exits 2 as designed) | |
| VRAM | — | |
| Driver | — | |
| CUDA runtime (torch build) | — | |
| PyTorch | not installed | |
| `torch.cuda.is_available()` | — | |
| Matmul smoke test | — | |
| Python | 3.13 (API runs on ≥3.11) | 3.11 |
| Node | 22 | — |
| Backend `/health` | ✅ 200 | — |
| Frontend → API (CORS) | ✅ | — |
| Model + commit | — | TripoSR @ `<commit>` |
| Weight checksum | — | |
| Inside container? | no | |

## How to verify the GPU column

```bash
# Local CUDA host
pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m gpu_worker.metrics.gpu_check            # exit 0 = usable GPU

# Modal
pip install modal && modal setup
modal run gpu_worker/metrics/modal_gpu_check.py --gpu T4
```

Commit the generated `docs/logs/gpu_check_*.json`, then copy the values into the table above.
