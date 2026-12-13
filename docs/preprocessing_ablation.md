# Preprocessing ablation

Question: does our preprocessing (segmentation, crop and centring) improve TripoSR's
reconstructions compared with feeding the whole photo? The plan says not to assume background
removal is always better. It is on by default only if the fixed comparison set supports it.

Status: **input side measured (below). Model side pending the GPU run.** The default stays
`auto` *provisionally* until the mesh comparison is scored.

## Protocol

| | |
|---|---|
| Images | 10 from `benchmarks/datasets/manifest.csv` (same 10 for every variant) |
| Model | TripoSR @ `107cefd`, preset `default` (mc 256), fp32, same seed, loaded once for all variants |
| Variants | `off` = segmentation `none` (whole photo, aspect-preserving, centred on gray) · `on` = `auto` (alpha channel if present, else rembg U²-Net) · optional `border` = classical, no model |
| Held constant | canvas 512, foreground ratio 0.85, gray background, upscale cap 2×, glTF orientation |
| Per image × variant | success/failure code, mesh front + ¾ preview, vertices/faces, timings, peak VRAM |
| Manual scores (1–5) | object completeness, cropped regions (y/n), mesh noise, texture loss, plus a one-line reason |

Command (GPU machine):

```powershell
.venv-gpu\Scripts\python -m benchmarks.scripts.ablation_preprocessing `
    --input benchmarks\datasets\images --output outputs\ablation --model triposr --limit 10 `
    --variants off=none,border=border,on=auto
```

This produces `outputs/ablation/sheets/*.jpg` (original | per variant: model input, mesh front,
mesh ¾), `ablation_sheet.jpg`, `summary.md`, and `scores.csv` to fill in by hand. The script never
overwrites an existing `scores.csv`.

## Input-side results (measured 2026-12-12, CPU)

Set: the 14 example images shipped with TripoSR (MIT): 1 real phone photo (3024×4032 JPEG),
7 pre-cut RGBA PNGs and 6 renders on plain backgrounds. These are **not** our evaluation set.
They were used because they exist today and cover the cases the pipeline must handle.

![Model inputs per variant](weekly/assets/week03_preprocessing_variants.jpg)

| Variant | Clean object on all 14? | Median foreground fraction (of source) | Typical cost (CPU) |
|---|---|---|---|
| `off` (none) | n/a: whole frame | 100% | 10–140 ms |
| `border` (classical) | **No**: 5 of 14 visibly damaged | 19.8% | 20–280 ms |
| `on` (auto) | **Yes**, 14/14 | 26.1% | ~10 ms (alpha) / ~0.5 s (rembg, ~1 MP) / ~1.5 s (rembg, 12 MP) |

Observations:

1. **`off` changes more than the background.** Pre-cut PNGs have black RGB under their transparent
   pixels, so with segmentation off the model sees the object on **black**, not on the 50% gray it
   was trained with. On the phone photo the toy fills about 30% of the canvas instead of 85%, and the
   chair texture behind it is part of the input.
2. **The classical `border` backend fails in predictable ways.**
   - Dark objects on black backdrops (police_woman, chair legs, the hamburger's plate) lose their dark parts.
   - Object regions that match the backdrop colour and touch the border are removed (iso_house's white roof).
   - On a textured real background it leaves holes (phone photo, under the toy).
   - It is fine on plain, light backdrops (fox, teapot, robot, stripes, unicorn).
3. **`auto` routed correctly.** It used the alpha channel on all 7 pre-cut PNGs (no model needed,
   ~10 ms) and rembg on the 7 others. No crop cut into an object, and no image needed the
   full-frame fallback.
4. **Bugs found by running this** (all fixed, with regression tests):
   - `border` punched backdrop-coloured interior regions out of objects. Fixed: background must be connected to the image border.
   - An object touching the border pushed the noise estimate up until nothing counted as foreground. Fixed: 75th percentile instead of 95th.
   - The "empty mask" threshold (0.2%) rejected a real 40×30 px object. Fixed: 0.05%.
   - `auto` required rembg even for pre-cut PNGs.

## Model-side results (pending GPU run)

| Variant | Succeeded | Completeness (median) | Cropped regions | Mesh noise (median) | Texture loss (median) | Warm e2e ms (median) |
|---|---|---|---|---|---|---|
| off | | | | | | |
| border | | | | | | |
| on | | | | | | |

Per-image notes and the five worst cases go here, with sheet images in `docs/weekly/assets/`.

## Decision

- **Provisional default: `auto`.** The input-side evidence is strong: `off` feeds the model a
  background it wasn't trained on and a small object. It is not proof of better meshes. Revisit
  once the table above is filled.
- **`border` is not a default.** It stays available as a no-download option for plain light
  backdrops and as an ablation point.
- **`empty_mask=error`** by default. A full-frame fallback on a photo where segmentation found
  nothing mostly produces a slab of background, so failing loudly is more honest. `full_frame`
  remains available.
