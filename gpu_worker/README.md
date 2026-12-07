# GPU worker

| Path | Role |
|---|---|
| `generate_3d.py` | CLI: images → validated meshes + timings (week 2) |
| `models/adapter.py` | `ModelAdapter` protocol, `run_model()`, error codes |
| `models/triposr.py` | TripoSR baseline (source in `third_party/TripoSR` @ `107cefd`) |
| `models/fake.py` | deterministic CPU adapter for tests |
| `models/mcubes_shim.py` | scikit-image stand-in for `torchmcubes` |
| `export/glb.py` | atomic export + file validation |
| `metrics/telemetry.py` | CUDA-synchronized stage timers, peak VRAM |
| `metrics/gpu_check.py` | environment check (week 1) |
| `worker.py` | RQ worker (week 4) |

Setup and usage: [docs/runbook/gpu_setup.md](../docs/runbook/gpu_setup.md).
