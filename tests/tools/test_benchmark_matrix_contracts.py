from __future__ import annotations

import json
import sys
from dataclasses import replace
from importlib import import_module

import pytest

pytest.importorskip("jaxtyping")
pytest.importorskip("beartype")
bench = import_module("tools.benchmark_matrix_contracts")


def test_real_cpu_pairs(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", [
        "benchmark", "--device", "cpu", "--batch-size", "4", "--adam-steps", "2",
        "--lbfgs-steps", "1", "--basin-hops", "0", "--pairs", "2",
    ])
    bench.main()
    report = json.loads(capsys.readouterr().out)
    assert report["device"] == "cpu"
    assert report["gpu"] is None
    assert [r["config"]["mode"] for r in report["results"]] == ["M1_10_126", "M3_10_126_120_scpv"]
    for result in report["results"]:
        assert [p["first"] for p in result["pairs"]] == ["direct", "checked"]
        for pair in result["pairs"]:
            direct, checked = pair["direct"], pair["checked"]
            assert direct["calls"]["cpu_grad_batch_4"] == 2
            assert direct["calls"]["cpu_eval_batch_4"] == 1
            assert direct["calls"]["numpy"] >= 4
            assert checked["calls"] == direct["calls"]
            assert checked["chi2"] == pytest.approx(direct["chi2"], rel=1e-9, abs=1e-10)
            expected = 100 * (checked["wall_ms"] / direct["wall_ms"] - 1)
            assert pair["overhead_pct"] == pytest.approx(expected)
        a, b = result["pairs"]
        assert result["median_overhead_pct"] == pytest.approx((a["overhead_pct"] + b["overhead_pct"]) / 2)


def test_reject_cpu_routed_cuda_batch(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark", "--device", "cuda", "--batch-size", "256"])
    with pytest.raises(SystemExit, match="2"):
        bench.main()
    assert "Stage 1 routes batches up to 256 to CPU" in capsys.readouterr().err


def test_reject_mismatched_work_or_results() -> None:
    sample = bench.Sample(12.0, {"cuda_grad_batch_512": 64}, 0.5, 0.7, True)
    with pytest.raises(RuntimeError, match="Different workloads"):
        bench._overhead(sample, replace(sample, calls={"cpu_grad_batch_512": 64}))
    for change in ({"chi2": 1.5}, {"loss": 0.9}, {"viable": False}):
        with pytest.raises(RuntimeError, match="Fit parity failed"):
            bench._overhead(sample, replace(sample, **change))


@pytest.mark.parametrize(
    ("function", "message"),
    [("checked_takagi", "NumPy contract inactive"), ("checked_neutrino_takagi", "PyTorch contract inactive")],
)
def test_disabled_contracts_rejected(monkeypatch: pytest.MonkeyPatch, function: str, message: str) -> None:
    monkeypatch.setattr(bench, function, lambda *_: None)
    with pytest.raises(RuntimeError, match=message):
        bench._verify_contracts_active()
