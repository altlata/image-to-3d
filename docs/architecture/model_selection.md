# Model selection (week 1 feasibility)

Decision rule from the plan: pick one baseline plus a named backup now, prove it loads in week 2,
and after week 2 run only **one** backend in the MVP.

## Candidates

| | TripoSR | Stable Fast 3D (SF3D) |
|---|---|---|
| Role | **Baseline** | **Preferred textured path** (evaluate in week 2) |
| Code | github.com/VAST-AI-Research/TripoSR | github.com/Stability-AI/stable-fast-3d |
| Weights | huggingface.co/stabilityai/TripoSR | huggingface.co/stabilityai/stable-fast-3d (gated, accept license on HF) |
| License | MIT (code and weights) | Stability AI Community License: free for non-commercial use and for orgs under $1M annual revenue |
| Output | Mesh with vertex colors; `--bake-texture` for a texture atlas | UV-unwrapped textured mesh with material params, GLB |
| VRAM (reported) | ~6 GB default, single image | To measure in week 2 |
| Relationship | — | Built on TripoSR |

Optional after week 8, comparison only: TRELLIS-family and Hunyuan3D-family models. They need more VRAM
and Hunyuan has regional license limits.

## Choice

- **Baseline:** TripoSR. Permissive license, smallest dependency surface, well-known VRAM footprint.
- **Backup / upgrade:** SF3D, if it installs cleanly and fits VRAM. Its native UV-textured GLB output
  matches the week-7 goal ("GLB with embedded materials") better than baked vertex colors.
- **Exit rule:** if neither loads reliably by end of week 2, keep TripoSR geometry-only and make
  texture export a critical task before week 7.

## Week-1 feasibility checklist

- [x] Read official install and license docs for both candidates (this file)
- [ ] Run `gpu_check` on the target GPU and commit the JSON report to `docs/logs/`
- [ ] Clone TripoSR at a fixed commit, run its official `run.py` on one example image, record the commit hash
- [ ] Accept the SF3D license on Hugging Face (needed before week 2)
- [ ] Fill in `docs/architecture/compatibility.md`

## Things to record in week 2

Exact model repo commit, weight revision and checksum, dtype, input resolution, GPU model, driver,
CUDA runtime, torch build, and the pip lockfile. These go in `compatibility.md` and every
benchmark row.
