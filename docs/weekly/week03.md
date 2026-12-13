# Week 03: Computer vision preprocessing pipeline

Status: 🟡 pipeline, tests and ablation tooling done. The input-side comparison is measured on 14
images. The model-side ablation (meshes for 10 images, preprocessing on vs off) needs the GPU run.

## Exit criteria

| Criterion | Status | Evidence |
|---|---|---|
| One CLI pipeline handles mixed valid PNG/JPEG inputs | ✅ | `python -m gpu_worker.preprocessing.pipeline`: 14/14 on mixed JPEG / RGB PNG / RGBA PNG (3024×4032 down to 512×512) |
| ≥ 10 side-by-side comparison results | 🟡 input side ✅ (14 images × 3 variants); mesh side pending | `docs/preprocessing_ablation.md`, `docs/weekly/assets/week03_preprocessing_variants.jpg` |
| Preprocessing never mutates the original upload | ✅ | `test_original_file_is_never_modified` (sha256 before = after) |

## Required artifacts

| Artifact | Status |
|---|---|
| `gpu_worker/preprocessing/pipeline.py` | ✅ |
| `tests/unit/test_preprocessing.py` | ✅ 37 tests |
| `docs/preprocessing_ablation.md` | 🟡 protocol + input-side results; mesh table pending |

## What was built

**Stage 1: `load_image()` validates and normalises.**
- Accepts only `.png`, `.jpg` and `.jpeg`, and the file's magic bytes must be PNG or JPEG. A
  mismatched extension gets a warning and the content wins.
- Checks file size against `max_file_mb` (default 10).
- Checks the pixel count from the header before decoding (40 MP default), as a decompression-bomb guard.
- Fully decodes the file, so truncated JPEGs fail here, not mid-pipeline.
- Applies EXIF orientation and records it.
- Normalises the mode: L, CMYK and 16-bit become RGB; LA and palette with transparency become RGBA.
- Checks the minimum shortest edge (256 px). Errors use stable codes: `unsupported_format`,
  `corrupt_image`, `file_too_large`, `image_too_large`, `image_too_small`, `file_not_found`.

**Stage 2: `Preprocessor.run()` builds the model input.**
- Works on a copy capped at 2048 px; the bbox is reported in original pixels.
- Segmentation backends are pluggable: `auto` (alpha if present, else rembg), `alpha`, `rembg`,
  `border` (classical, no model) and `none`.
- Mask cleanup drops specks under 10% of the largest component and keeps real holes.
- An empty mask is either an error (`no_foreground`, the default) or a full-frame fallback with a warning.
- The foreground bbox gets 2% padding.
- Resizing keeps the aspect ratio (INTER_AREA to shrink, Lanczos to enlarge), with an upscale cap
  of 2× and a warning when it applies.
- The object is centred on a 512 canvas: gray (TripoSR's convention), white or transparent.
- Output names are fixed: `preprocessed.png`, `mask.png`, `preprocess.json` (bbox, foreground
  fraction, fill, upscale factor, timings, source sha256, warnings).

**Integration.**
- TripoSR's adapter now uses this pipeline instead of upstream's helpers.
- Adapters cache one `Preprocessor` per config, so the ablation reuses a single loaded model across variants.
- New CLI flags: `--segmentation`, `--canvas-size`, `--background`, `--max-upscale`,
  `--empty-mask`, `--max-file-mb`, `--min-edge-px`.
- New benchmark columns: `segmentation`, `foreground_fraction`, `object_fill`.

**Ablation tooling.**
- `benchmarks/scripts/ablation_preprocessing.py` runs the same images and model settings once per
  variant and writes contact sheets, a summary and a never-overwritten manual scoring template.
- `gpu_worker/export/preview.py` is a CPU mesh preview renderer (OpenCV painter's algorithm,
  flat-shaded vertex colours). It renders about 80k faces in roughly 0.15 s for two views, needs no
  OpenGL, and runs on Windows.

## Bugs found this week (all with regression tests)

1. The `border` backend removed object regions that matched the backdrop colour (a white face on a
   white backdrop). The background now has to be connected to the image border.
2. An object touching the image edge inflated the border-noise estimate, so nothing counted as
   foreground. The estimate now uses the 75th percentile, which is robust up to 25% border coverage.
3. The "empty mask" threshold of 0.2% rejected a real 40×30 px object. It is now 0.05%.
4. `auto` imported rembg even when every image was a pre-cut PNG, which broke CPU-only CI. A missing
   rembg is now reported only for an image that actually needs it.
5. `preprocess.json` failed to serialise numpy booleans and ints.

## Verification

```
$ pytest -q                                  → 67 passed (also in a CI env WITHOUT rembg)
$ ruff check backend gpu_worker tests benchmarks → All checks passed!
$ python -m gpu_worker.preprocessing.pipeline --input <14 TripoSR examples> --output out
  [ ok ] captured.jpeg: rembg  fg=16.0%  fill=85%  1555 ms     (3024×4032 phone photo)
  [ ok ] chair.png: alpha  fg=23.2%  fill=85%  7 ms
  ...
  [done] 14/14 ok
$ python -m benchmarks.scripts.ablation_preprocessing --model fake ...  → sheets + summary + scores.csv
```

## To finish week 3 (on the RTX 4090, after week 2's setup)

```powershell
.venv-gpu\Scripts\python -m benchmarks.scripts.ablation_preprocessing `
    --input benchmarks\datasets\images --output outputs\ablation --model triposr --limit 10 `
    --variants off=none,border=border,on=auto
```

Then look at `outputs\ablation\sheets\`, fill in `scores.csv`, copy `summary.md` and the scores
into `docs/preprocessing_ablation.md`, and confirm or overturn the provisional `auto` default.

## Known limitations

- rembg runs on the CPU through onnxruntime: about 0.5 s per ~1 MP image and 1.5 s for 12 MP. It
  counts in `preprocessing_ms`. A GPU onnxruntime build is a week-5 option if it matters.
- Segmentation quality on cluttered or multi-object photos is not solved. Those are out of scope
  per the plan and are kept in the dataset as documented failures.
- The preview renderer is for contact sheets only: no textures and no anti-aliased silhouettes
  against the background beyond OpenCV's line AA.
