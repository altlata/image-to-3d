"""Week 3 preprocessing tests: validation, normalisation, segmentation, crop and canvas.

Plan-required cases: wrong extension, truncated JPEG, EXIF rotation, transparent PNG,
very small object, empty mask. Plus the safety cases the API will rely on in week 4.
"""
import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from gpu_worker.preprocessing.pipeline import (
    InputLimits,
    PreprocessConfig,
    PreprocessError,
    Preprocessor,
    load_image,
)
from gpu_worker.preprocessing.segmentation import BorderSegmenter, clean_mask, has_meaningful_alpha

BG = (235, 235, 235)


def _photo(w=640, h=480, box=(240, 140, 400, 340), color=(200, 40, 40), bg=BG) -> Image.Image:
    """A plain backdrop with one rectangular 'object'."""
    arr = np.zeros((h, w, 3), np.uint8)
    arr[:] = bg
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = color
    return Image.fromarray(arr)


def _save(img: Image.Image, path, **kw):
    img.save(path, **kw)
    return path


def _pre(**kw) -> Preprocessor:
    return Preprocessor(PreprocessConfig(**kw))


# ---------------------------------------------------------------- stage 1: validation
def test_wrong_extension_is_rejected(tmp_path) -> None:
    path = _save(_photo(), tmp_path / "photo.webp", format="PNG")
    with pytest.raises(PreprocessError) as err:
        load_image(path)
    assert err.value.code == "unsupported_format"


def test_non_image_with_image_extension_is_rejected(tmp_path) -> None:
    path = tmp_path / "notes.png"
    path.write_text("hello, not a png")
    with pytest.raises(PreprocessError) as err:
        load_image(path)
    assert err.value.code == "corrupt_image"


def test_truncated_jpeg_is_rejected(tmp_path) -> None:
    buf = io.BytesIO()
    _photo().save(buf, format="JPEG", quality=90)
    path = tmp_path / "truncated.jpg"
    path.write_bytes(buf.getvalue()[: len(buf.getvalue()) // 2])
    with pytest.raises(PreprocessError) as err:
        load_image(path)
    assert err.value.code == "corrupt_image"


def test_empty_file_is_rejected(tmp_path) -> None:
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(PreprocessError) as err:
        load_image(path)
    assert err.value.code == "corrupt_image"


def test_mismatched_extension_uses_content_with_warning(tmp_path) -> None:
    path = _save(_photo(), tmp_path / "actually_png.jpg", format="PNG")
    loaded = load_image(path)
    assert loaded.format == "png"
    assert any("content is PNG" in w for w in loaded.warnings)


def test_exif_rotation_is_applied(tmp_path) -> None:
    # Stored landscape 640x480; orientation 6 means "rotate 90° CW to display" -> portrait.
    img = _photo(box=(0, 0, 80, 80))  # red square in the stored top-left corner
    exif = Image.Exif()
    exif[274] = 6
    path = _save(img, tmp_path / "rotated.jpg", format="JPEG", exif=exif.tobytes(), quality=95)
    loaded = load_image(path)
    assert loaded.original_size == (640, 480)
    assert loaded.size == (480, 640)
    assert loaded.exif_orientation == 6
    # After a 90° CW rotation the stored top-left corner ends up top-right.
    arr = np.asarray(loaded.image)
    assert arr[20, -20, 0] > 150 and arr[20, -20, 1] < 100
    assert any("EXIF orientation 6" in w for w in loaded.warnings)


def test_file_size_limit(tmp_path) -> None:
    noise = np.random.default_rng(0).integers(0, 255, (600, 600, 3), np.uint8)
    path = _save(Image.fromarray(noise), tmp_path / "big.png", format="PNG")
    with pytest.raises(PreprocessError) as err:
        load_image(path, InputLimits(max_file_mb=0.1))
    assert err.value.code == "file_too_large"


def test_pixel_limit_checked_before_decoding(tmp_path) -> None:
    path = _save(_photo(w=1000, h=1000, box=(1, 1, 2, 2)), tmp_path / "wide.png", format="PNG")
    with pytest.raises(PreprocessError) as err:
        load_image(path, InputLimits(max_pixels=500_000))
    assert err.value.code == "image_too_large"


def test_too_small_image(tmp_path) -> None:
    path = _save(_photo(w=300, h=200, box=(100, 50, 200, 150)), tmp_path / "small.png", format="PNG")
    with pytest.raises(PreprocessError) as err:
        load_image(path)
    assert err.value.code == "image_too_small"


def test_missing_file(tmp_path) -> None:
    with pytest.raises(PreprocessError) as err:
        load_image(tmp_path / "missing.png")
    assert err.value.code == "file_not_found"


@pytest.mark.parametrize(
    ("make", "expected_mode"),
    [
        (lambda: _photo().convert("L"), "RGB"),
        (lambda: _photo().convert("CMYK"), "RGB"),
        (lambda: _photo().convert("RGBA"), "RGBA"),
        (lambda: _photo().convert("LA"), "RGBA"),
        (lambda: Image.fromarray((np.arange(512 * 512).reshape(512, 512) % 65535).astype(np.uint16)), "RGB"),
    ],
)
def test_modes_are_normalised(tmp_path, make, expected_mode) -> None:
    img = make()
    fmt = "JPEG" if img.mode == "CMYK" else "PNG"
    path = _save(img, tmp_path / f"m.{'jpg' if fmt == 'JPEG' else 'png'}", format=fmt)
    assert load_image(path).image.mode == expected_mode


def test_palette_png_with_transparency_keeps_alpha(tmp_path) -> None:
    rgba = np.zeros((300, 300, 4), np.uint8)
    rgba[100:200, 100:200] = (10, 200, 10, 255)
    img = Image.fromarray(rgba, "RGBA").convert("P", palette=Image.ADAPTIVE)
    img.info["transparency"] = img.getpixel((0, 0))
    path = _save(img, tmp_path / "pal.png", format="PNG", transparency=img.getpixel((0, 0)))
    loaded = load_image(path)
    assert loaded.image.mode == "RGBA"
    assert has_meaningful_alpha(np.asarray(loaded.image))


def test_original_file_is_never_modified(tmp_path) -> None:
    path = _save(_photo(), tmp_path / "orig.jpg", format="JPEG")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = load_image(path)
    _pre(segmentation="border").run(loaded, tmp_path / "out")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before == loaded.sha256
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "mask.png", "preprocess.json", "preprocessed.png"]


# ---------------------------------------------------------------- stage 2: segmentation + crop
def test_transparent_png_uses_alpha_and_crops_to_object(tmp_path) -> None:
    rgba = np.zeros((600, 600, 4), np.uint8)
    rgba[100:400, 350:450] = (20, 120, 220, 255)  # tall object, off-centre (needs < 2x upscale)
    path = _save(Image.fromarray(rgba, "RGBA"), tmp_path / "cut.png", format="PNG")
    result = _pre().run(load_image(path))  # auto -> alpha, no rembg needed
    info = result.info
    assert info["segmentation_used"] == "alpha"
    x0, y0, x1, y1 = info["bbox_xyxy_original"]
    assert (x0, y0) <= (350, 100) and (x1, y1) >= (450, 400)
    assert x1 - x0 < 120 and y1 - y0 < 320  # padding is small
    # The padded crop's longer side (height) fills foreground_ratio of the canvas, centred.
    assert max(info["object_size_on_canvas"]) == round(0.85 * 512)
    assert info["object_size_on_canvas"][1] > info["object_size_on_canvas"][0]
    mask = np.asarray(result.mask)
    ys, xs = np.nonzero(mask > 128)
    assert abs((xs.min() + xs.max()) / 2 - 256) <= 2 and abs((ys.min() + ys.max()) / 2 - 256) <= 2
    # Background is TripoSR's 50% gray, object colour preserved.
    out = np.asarray(result.image)
    assert tuple(out[5, 5]) == (127, 127, 127)
    assert tuple(out[256, 256]) == (20, 120, 220)


def test_border_segmentation_on_plain_backdrop(tmp_path) -> None:
    path = _save(_photo(), tmp_path / "p.png", format="PNG")
    info = _pre(segmentation="border").run(load_image(path)).info
    x0, y0, x1, y1 = info["bbox_xyxy_original"]
    assert abs(x0 - 240) <= 6 and abs(x1 - 400) <= 6 and abs(y0 - 140) <= 6 and abs(y1 - 340) <= 6


def test_border_segmentation_keeps_interior_backdrop_coloured_regions() -> None:
    # A red ring whose centre is backdrop-coloured: the centre is NOT background
    # (not connected to the border), so the object must stay solid.
    arr = np.asarray(_photo(box=(200, 100, 440, 380))).copy()
    arr[160:320, 260:380] = BG
    mask = BorderSegmenter()(arr)
    assert mask[240, 320] == 255
    assert mask[5, 5] == 0


def test_very_small_object_upscale_is_capped(tmp_path) -> None:
    path = _save(_photo(w=800, h=800, box=(390, 390, 430, 420)), tmp_path / "tiny.png", format="PNG")
    result = _pre(segmentation="border", max_upscale=2.0).run(load_image(path))
    assert result.info["upscale_factor"] == pytest.approx(2.0)
    assert result.info["object_fill"] < 0.85
    assert any("upscaling capped" in w for w in result.warnings)


def test_empty_mask_raises_by_default(tmp_path) -> None:
    path = _save(_photo(box=(0, 0, 0, 0)), tmp_path / "blank.png", format="PNG")  # backdrop only
    with pytest.raises(PreprocessError) as err:
        _pre(segmentation="border").run(load_image(path))
    assert err.value.code == "no_foreground"


def test_empty_mask_full_frame_fallback(tmp_path) -> None:
    path = _save(_photo(box=(0, 0, 0, 0)), tmp_path / "blank.png", format="PNG")
    result = _pre(segmentation="border", empty_mask="full_frame").run(load_image(path))
    assert result.info["fallback_full_frame"] is True
    assert any("falling back to the full frame" in w for w in result.warnings)


def test_empty_alpha_channel_is_no_foreground(tmp_path) -> None:
    rgba = np.zeros((400, 400, 4), np.uint8)  # fully transparent
    path = _save(Image.fromarray(rgba, "RGBA"), tmp_path / "clear.png", format="PNG")
    with pytest.raises(PreprocessError) as err:
        _pre(segmentation="alpha").run(load_image(path))
    assert err.value.code == "no_foreground"


def test_segmentation_none_uses_whole_frame(tmp_path) -> None:
    path = _save(_photo(w=800, h=400), tmp_path / "p.png", format="PNG")
    info = _pre(segmentation="none").run(load_image(path)).info
    assert info["bbox_xyxy_original"] == [0, 0, 800, 400]
    assert info["object_size_on_canvas"] == [round(0.85 * 512), round(0.85 * 512 / 2)]


def test_object_touching_border_warns(tmp_path) -> None:
    path = _save(_photo(box=(0, 100, 200, 300)), tmp_path / "edge.png", format="PNG")
    result = _pre(segmentation="border").run(load_image(path))
    assert result.info["touches_border"] is True
    assert any("touches the image border" in w for w in result.warnings)


def test_large_photo_is_processed_on_a_working_copy(tmp_path) -> None:
    path = _save(_photo(w=3000, h=4000, box=(1000, 1200, 2000, 2800)), tmp_path / "big.jpg",
                 format="JPEG", quality=85)
    result = _pre(segmentation="border").run(load_image(path, InputLimits(max_file_mb=20)))
    assert result.info["work_scale"] == pytest.approx(2048 / 4000)
    x0, y0, x1, y1 = result.info["bbox_xyxy_original"]  # reported in ORIGINAL pixels
    assert abs(x0 - 1000) < 40 and abs(y0 - 1200) < 40
    assert abs(x1 - 2000) < 40 and abs(y1 - 2800) < 40


@pytest.mark.parametrize(("background", "mode", "corner"), [
    ("gray", "RGB", (127, 127, 127)), ("white", "RGB", (255, 255, 255)),
    ("transparent", "RGBA", (0, 0, 0, 0))])
def test_background_modes(tmp_path, background, mode, corner) -> None:
    path = _save(_photo(), tmp_path / "p.png", format="PNG")
    out = _pre(segmentation="border", background=background).run(load_image(path)).image
    assert out.mode == mode and out.size == (512, 512)
    assert tuple(np.asarray(out)[0, 0]) == corner


def test_clean_mask_drops_specks_but_keeps_parts() -> None:
    mask = np.zeros((200, 200), np.uint8)
    mask[50:150, 50:150] = 255   # main object
    mask[60:90, 160:190] = 255   # second real part (9% of main) -> dropped at 10%
    mask[5:7, 5:7] = 255         # speck
    soft, keep = clean_mask(mask, min_component_ratio=0.05)
    assert keep[100, 100] == 255 and keep[70, 170] == 255
    assert keep[6, 6] == 0 and soft[6, 6] == 0


def test_preprocess_json_is_complete(tmp_path) -> None:
    path = _save(_photo(), tmp_path / "p.png", format="PNG")
    _pre(segmentation="border").run(load_image(path), tmp_path / "o")
    info = json.loads((tmp_path / "o" / "preprocess.json").read_text())
    for key in ("segmentation_used", "bbox_xyxy_original", "foreground_fraction", "object_fill",
                "upscale_factor", "source_sha256", "timings_ms", "config", "warnings"):
        assert key in info


@pytest.mark.parametrize("kwargs", [{"segmentation": "magic"}, {"foreground_ratio": 1.5},
                                    {"canvas_size": 10}, {"max_upscale": 0.5}])
def test_invalid_config(kwargs) -> None:
    with pytest.raises(ValueError):
        PreprocessConfig(**kwargs)


def test_auto_without_rembg_still_handles_precut_png(tmp_path, monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_rembg(name, *args, **kwargs):
        if name == "rembg":
            raise ImportError("no rembg")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rembg)
    pre = _pre()  # auto
    pre.warm_up()  # must not raise
    rgba = np.zeros((300, 300, 4), np.uint8)
    rgba[50:250, 100:200] = (200, 10, 10, 255)
    cut = _save(Image.fromarray(rgba, "RGBA"), tmp_path / "cut.png", format="PNG")
    assert pre.run(load_image(cut)).info["segmentation_used"] == "alpha"
    photo = _save(_photo(), tmp_path / "photo.png", format="PNG")
    with pytest.raises(ImportError, match="rembg is not installed"):
        pre.run(load_image(photo))
