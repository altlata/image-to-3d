from PIL import Image

from benchmarks.scripts.summarize_runs import main as summarize_main
from gpu_worker.generate_3d import main as generate_main


def test_summary_separates_cold_and_warm(tmp_path, capsys) -> None:
    for i in range(6):
        img = Image.new("RGB", (300, 300), (235, 235, 235))
        img.paste(Image.new("RGB", (120, 160), (40 * i + 10, 90, 30)), (90, 70))
        img.save(tmp_path / f"img{i}.png")
    out = tmp_path / "out"
    assert generate_main(["--input", str(tmp_path), "--output", str(out), "--model", "fake",
                          "--device", "cpu", "--segmentation", "border"]) == 0
    capsys.readouterr()
    assert summarize_main([str(out / "runs.csv")]) == 0
    text = capsys.readouterr().out
    assert "| cold | 1 |" in text
    assert "| warm | 5 |" in text
    assert "succeeded: 6" in text
