"""Smoke tests for the benchmark scripts — reduced settings for speed."""
from pathlib import Path

import pytest


@pytest.mark.slow
def test_noise_benchmark_runs_end_to_end(tmp_path, monkeypatch):
    import benchmarks.noise_benchmark as nb

    monkeypatch.setattr(nb, "EPOCHS", 2)
    monkeypatch.setattr(nb, "NOISE_LEVELS", [0.0, 0.3])

    results = nb.run(output_dir=tmp_path)

    assert len(results) == 6  # 2 noise levels x 3 optimizers
    assert (tmp_path / "noise_benchmark.csv").exists()
    assert (tmp_path / "noise_benchmark.png").exists()
    for row in results:
        assert 0.0 <= row["accuracy"] <= 1.0
        assert row["grad_std"] >= 0.0


@pytest.mark.slow
def test_continual_benchmark_runs_end_to_end(tmp_path, monkeypatch):
    import benchmarks.continual_benchmark as cb

    monkeypatch.setattr(cb, "EPOCHS_A", 2)
    monkeypatch.setattr(cb, "EPOCHS_B", 2)

    results = cb.run(output_dir=tmp_path)

    assert "sgd" in results and "daeg" in results
    for key in ("acc_a_before", "acc_a_after", "acc_b", "backward_transfer"):
        assert key in results["sgd"]
        assert key in results["daeg"]
    assert (tmp_path / "continual_benchmark.json").exists()


@pytest.mark.slow
def test_scale_benchmark_runs_end_to_end(monkeypatch):
    import benchmarks.scale_benchmark as sb

    monkeypatch.setattr(sb, "N_STEPS", 5)
    monkeypatch.setattr(sb, "N_WARMUP", 2)
    monkeypatch.setattr(sb, "SIZES", {"10K": 35})

    results = sb.run()

    assert "10K" in results
    entry = results["10K"]
    assert entry["n_params"] > 0
    assert entry["optimizer_path"]["ms_per_step"] > 0
    assert entry["fast_path"]["ms_per_step"] > 0
