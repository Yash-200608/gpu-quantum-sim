import sys

import pytest
import torch

from bench.circuits import CIRCUITS
from bench.plot import render
from bench.run_bench import BACKENDS, run_aer, run_suite


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_bench_smoke_small_n(name):
    backends = ["aer_cpu"] + (["ours"] if torch.cuda.is_available() else [])
    results = run_suite(circuits=[name], sizes=[4], backends=backends, precisions=["double"], repeats=1)
    assert {r["backend"] for r in results["rows"]} == set(backends)
    assert all(r["seconds"] > 0 for r in results["rows"])


def test_results_record_versions_and_hardware():
    results = run_suite(circuits=["ghz"], sizes=[4], backends=["aer_cpu"], precisions=["double"], repeats=1)
    assert {"torch", "qiskit", "qiskit_aer", "platform", "gpu", "cpu_count"} <= set(results["environment"])
    assert set(BACKENDS) == {"ours", "aer_cpu", "aer_gpu"}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only Aer crash")
def test_aer_cpu_single_precision_is_skipped_on_windows():
    results = run_suite(circuits=["ghz"], sizes=[4], backends=["aer_cpu"], precisions=["single"], repeats=1)
    assert all(r["seconds"] is None and "Windows" in r["error"] for r in results["rows"])


def test_render_writes_table_and_plots(tmp_path):
    row = {"circuit": "ghz", "n": 4, "backend": "ours", "precision": "single", "fusion": None, "seconds": 0.5}
    failed = row | {"n": 5, "seconds": None, "error": "out of memory"}
    results = {"environment": {"gpu": "Test GPU"}, "repeats": 5, "limit_s": 20.0, "rows": [row, failed]}
    render(results, tmp_path)
    text = (tmp_path / "benchmarks.md").read_text(encoding="utf-8")
    assert "Test GPU" in text and "0.5000" in text and "out of memory" in text
    assert (tmp_path / "ghz_single.png").stat().st_size > 0


def test_aer_simulates_every_qubit():
    result = run_aer(CIRCUITS["ghz"](12), "double", "CPU", True)
    assert result.results[0].metadata["num_qubits"] == 12
