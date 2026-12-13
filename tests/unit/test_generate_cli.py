"""End-to-end CLI behaviour with the fake adapter (no GPU, no weights)."""
import csv
import json

import pytest
from PIL import Image

from gpu_worker.config import GenerationConfig
from gpu_worker.generate_3d import RUN_COLUMNS, main
from gpu_worker.metrics.telemetry import Telemetry
from gpu_worker.models.adapter import GenerationError, get_adapter, run_model
from gpu_worker.preprocessing.pipeline import PreprocessConfig

# CPU-only, no model download: fake model + classical segmentation.
FAKE = ["--model", "fake", "--device", "cpu", "--segmentation", "border"]


def _img(path, color=(200, 80, 40), size=(400, 320), mode="RGB", backdrop=(235, 235, 235)):
    """An object (centre rectangle) on a plain backdrop, like a product photo."""
    bg = (*backdrop, 255) if mode == "RGBA" else backdrop
    img = Image.new(mode, size, bg if mode != "RGBA" else (0, 0, 0, 0))
    w, h = size
    obj = Image.new(mode, (w // 3, h // 2), color)
    img.paste(obj, (w // 3, h // 4))
    img.save(path)
    return path


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_success_writes_mesh_meta_manifest_and_rows(tmp_path) -> None:
    inputs = tmp_path / "in"
    inputs.mkdir()
    _img(inputs / "a.png")
    _img(inputs / "b.jpg", color=(20, 160, 90))
    out, runs = tmp_path / "out", tmp_path / "runs.csv"

    code = main(["--input", str(inputs), "--output", str(out), *FAKE, "--results-csv", str(runs)])

    assert code == 0
    for image_id in ("a", "b"):
        assert (out / image_id / "mesh.glb").stat().st_size > 0
        for name in ("preprocessed.png", "mask.png", "preprocess.json"):
            assert (out / image_id / name).exists()
        meta = json.loads((out / image_id / "meta.json").read_text())
        assert meta["mesh"]["vertices"] > 0
        assert {"preprocessing", "inference", "mesh_extraction", "export"} <= set(meta["timings_ms"])
        assert meta["preprocess"]["segmentation_used"] == "border"
    rows = _read_csv(runs)
    assert list(rows[0]) == RUN_COLUMNS
    assert [r["run_type"] for r in rows] == ["cold", "warm"]
    assert rows[0]["load_ms"] != "" and rows[1]["load_ms"] == ""  # load never mixed into warm rows
    assert all(r["success"] == "True" for r in rows)
    assert all(r["segmentation"] == "border" and float(r["object_fill"]) > 0.5 for r in rows)
    manifest = _read_csv(out / "manifest.csv")
    assert [m["image_id"] for m in manifest] == ["a", "b"]


def test_partial_failure_exits_1_and_records_error_codes(tmp_path) -> None:
    good = _img(tmp_path / "good.png")
    black = _img(tmp_path / "black.png", color=(0, 0, 0))  # black object -> fake empty_mesh
    blank = _img(tmp_path / "blank.png", color=(235, 235, 235))  # nothing but backdrop
    small = tmp_path / "small.png"
    Image.new("RGB", (200, 150), (9, 9, 9)).save(small)
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"\xff\xd8\xff\xe0 truncated")
    unsupported = tmp_path / "x.webp"
    unsupported.write_bytes(b"RIFF")
    out = tmp_path / "out"

    code = main(["--input", str(good), str(black), str(blank), str(small), str(corrupt), str(unsupported),
                 str(tmp_path / "missing.png"), "--output", str(out), *FAKE])

    assert code == 1
    rows = {r["image_id"]: r for r in _read_csv(out / "runs.csv")}
    assert rows["good"]["success"] == "True"
    assert rows["black"]["error_code"] == "empty_mesh"
    assert rows["blank"]["error_code"] == "no_foreground"
    assert rows["small"]["error_code"] == "invalid_input"
    assert rows["corrupt"]["error_code"] == "invalid_input"
    assert rows["x"]["error_code"] == "invalid_input"
    assert rows["missing"]["error_code"] == "invalid_input"
    assert not (out / "black" / "mesh.glb").exists(), "no silent empty output"


def test_invalid_file_first_does_not_steal_the_cold_run(tmp_path) -> None:
    bad = tmp_path / "a_bad.jpg"
    bad.write_bytes(b"\xff\xd8 not a jpeg")
    _img(tmp_path / "b_good.png")
    _img(tmp_path / "c_good.png", color=(1, 2, 250))
    out = tmp_path / "out"
    main(["--input", str(tmp_path), "--output", str(out), *FAKE])
    rows = {r["image_id"]: r for r in _read_csv(out / "runs.csv")}
    assert rows["a_bad"]["run_type"] == "" and rows["a_bad"]["load_ms"] == ""
    assert rows["b_good"]["run_type"] == "cold" and rows["b_good"]["load_ms"] != ""
    assert rows["c_good"]["run_type"] == "warm"


def test_repeats_produce_one_row_each(tmp_path) -> None:
    _img(tmp_path / "a.png")
    out = tmp_path / "out"
    assert main(["--input", str(tmp_path / "a.png"), "--output", str(out), *FAKE, "--repeats", "3"]) == 0
    assert [r["run_type"] for r in _read_csv(out / "runs.csv")] == ["cold", "warm", "warm"]


def test_no_inputs_exits_2(tmp_path, capsys) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--input", str(empty), "--output", str(tmp_path / "o"), *FAKE]) == 2
    assert "no input images" in capsys.readouterr().err


def test_triposr_without_setup_fails_loudly(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("TRIPOSR_PATH", str(tmp_path / "nowhere"))
    _img(tmp_path / "a.png")
    code = main(["--input", str(tmp_path / "a.png"), "--output", str(tmp_path / "o"),
                 "--model", "triposr", "--device", "cpu"])
    assert code == 2
    assert "dependency_missing" in capsys.readouterr().err


def test_rgba_input_is_accepted(tmp_path) -> None:
    _img(tmp_path / "alpha.png", color=(10, 200, 10, 255), mode="RGBA")
    out = tmp_path / "o"
    # auto -> uses the alpha channel, so no rembg model is needed
    assert main(["--input", str(tmp_path / "alpha.png"), "--output", str(out),
                 "--model", "fake", "--device", "cpu"]) == 0
    assert json.loads((out / "alpha" / "meta.json").read_text())["preprocess"]["segmentation_used"] == "alpha"


def test_run_model_one_shot(tmp_path) -> None:
    config = GenerationConfig(device="cpu", preprocess=PreprocessConfig(segmentation="border"))
    result = run_model(_img(tmp_path / "a.png"), tmp_path / "o", config, model="fake")
    assert result.mesh.vertices > 0 and result.mesh_path.exists()


def test_quality_presets() -> None:
    assert GenerationConfig.from_preset("fast").mc_resolution == 128
    assert GenerationConfig.from_preset("high", mc_resolution=320).mc_resolution == 320
    with pytest.raises(ValueError):
        GenerationConfig.from_preset("ultra")


def test_generate_before_load_is_an_error(tmp_path) -> None:
    adapter = get_adapter("fake")
    with pytest.raises(RuntimeError):
        adapter.generate(Image.new("RGB", (8, 8)), tmp_path, GenerationConfig(device="cpu"), Telemetry())


def test_error_codes_are_validated() -> None:
    with pytest.raises(ValueError):
        GenerationError("not_a_code", "x")
