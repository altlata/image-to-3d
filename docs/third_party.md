# Third-party code, models and licenses

| Component | Source | Version / commit | License | Notes |
|---|---|---|---|---|
| TripoSR | github.com/VAST-AI-Research/TripoSR | `107cefdc244c39106fa830359024f6a2f1c78871`; weights `stabilityai/TripoSR` | MIT (code + weights) | baseline; cloned into `third_party/` (not vendored) |
| rembg (U²-Net) | github.com/danielgatis/rembg | 2.0.59 | MIT | week-2 background removal |
| scikit-image | scikit-image.org | 0.24.0 | BSD-3 | marching cubes fallback for torchmcubes |
| Stable Fast 3D | github.com/Stability-AI/stable-fast-3d | TBD (week 2) | Stability AI Community License | preferred textured path; gated weights |

Verify weight/dependency terms before any public or commercial use.

## Images used in docs

`docs/weekly/assets/week03_preprocessing_variants.jpg` is built from the example images in the TripoSR repository (`examples/`, MIT License, © Tripo AI & Stability AI). They are used only to show preprocessing behaviour and are not part of the evaluation set.
