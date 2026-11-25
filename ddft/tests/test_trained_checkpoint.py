"""trained_checkpoint must only return a FINISHED run's checkpoint (bug of 2026-11-23: an eval loop racing the
training evaluated intermediate epochs)."""
import json, os
from neural_ddft.utils import experiments as X


def _run(tmp_path, model, epochs, ckpts, final=False):
    run = tmp_path / "corrected" / "train" / model
    (run / "checkpoints").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"curriculum": [{"epochs": e} for e in epochs]}))
    for ep in ckpts:
        (run / "checkpoints" / f"hybrid_epoch_{ep:03d}.ckpt").write_text("x")
    if final:
        (run / "checkpoints" / "final.ckpt").write_text("x")
    return run


def test_unfinished_run_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(X.paths, "RESULTS_ROOT", str(tmp_path))
    _run(tmp_path, "T1/a", [40, 40], [5, 10, 60])
    assert X.trained_checkpoint("T1/a", {"output_root": "corrected"}) is None


def test_finished_run_returns_last_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(X.paths, "RESULTS_ROOT", str(tmp_path))
    run = _run(tmp_path, "T1/b", [40, 40], [5, 75, 80])
    assert X.trained_checkpoint("T1/b", {"output_root": "corrected"}) == str(run / "checkpoints" / "hybrid_epoch_080.ckpt")


def test_label_run_final_ckpt(tmp_path, monkeypatch):
    monkeypatch.setattr(X.paths, "RESULTS_ROOT", str(tmp_path))
    run = tmp_path / "corrected" / "train" / "T2" / "c" / "checkpoints"
    run.mkdir(parents=True); (run / "final.ckpt").write_text("x")
    assert X.trained_checkpoint("T2/c", {"output_root": "corrected"}) == str(run / "final.ckpt")


def test_missing_run_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(X.paths, "RESULTS_ROOT", str(tmp_path))
    assert X.trained_checkpoint("T1/none", {"output_root": "corrected"}) is None
