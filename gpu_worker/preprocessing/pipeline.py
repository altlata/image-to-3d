"""CV preprocessing pipeline.

EXIF orientation -> RGB/RGBA -> reject corrupt/oversized -> aspect-preserving resize
-> optional background segmentation -> foreground bbox + padding -> center on canvas.
Original upload is never modified. Background removal is on by default only if
the ablation (docs/preprocessing_ablation.md) supports it.
"""
# TODO(week 3)
