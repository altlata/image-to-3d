"""The GPU check must fail loudly (non-zero) when no GPU is usable, and still write a report."""
import builtins
import json

from gpu_worker.metrics import gpu_check


def _hide_torch(monkeypatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("hidden for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_missing_nvidia_smi_is_reported(monkeypatch) -> None:
    monkeypatch.setattr(gpu_check.shutil, "which", lambda _: None)
    result = gpu_check.run_nvidia_smi()
    assert result["available"] is False
    assert "not found" in result["error"]


def test_no_torch_exits_2_and_writes_report(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(gpu_check.shutil, "which", lambda _: None)
    _hide_torch(monkeypatch)
    code = gpu_check.main(["--out", str(tmp_path)])
    assert code == 2
    [report_file] = tmp_path.glob("gpu_check_*.json")
    report = json.loads(report_file.read_text())
    assert report["torch"]["installed"] is False
    assert report["nvidia_smi"]["available"] is False


def test_gpu_usable_requires_successful_smoke_test() -> None:
    assert not gpu_check.gpu_usable({"torch": {"cuda_available": False}})
    assert not gpu_check.gpu_usable(
        {"torch": {"cuda_available": True, "smoke_test": {"ok": False}}}
    )
    assert gpu_check.gpu_usable({"torch": {"cuda_available": True, "smoke_test": {"ok": True}}})
