# Evaluation datasets

Images live in `benchmarks/datasets/images/` and are **git-ignored**. Only manifests are committed.

## v1 (week 1) — `manifest.csv`

20 planned self-shot images: 15 "should work" cases plus 5 deliberate edge cases
(reflective, transparent, occluded, multi-object, low light) so failures are documented, not hidden.

Rows marked `TO CAPTURE` are a shot list. When a photo is taken:

1. Save it as `images/<image_id>.jpg` (or `.png`).
2. Fill `path`, `width`, `height` (`python -m benchmarks.scripts.fill_manifest` — TODO, or by hand).
3. Remove `TO CAPTURE` from `notes`.

Shooting guidance: one object, plain background, object fills ~40–70% of the frame,
diffuse light, phone main camera, no zoom. Only use images you own or have a clear license for
(`source`/`license` columns are required).

## eval30 (week 8) — `eval30.csv`

Expanded to 30 images with outcome and 1–5 quality scores.
