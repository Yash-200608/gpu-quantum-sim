import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import qiskit
import qiskit_aer
import torch
from qiskit_aer import AerSimulator

from bench.circuits import CIRCUITS
from bench.plot import render
from qsim.measure import probabilities
from qsim.qiskit_bridge import to_qiskit

DTYPES = {"single": torch.complex64, "double": torch.complex128}
BACKENDS = ("ours", "aer_cpu", "aer_gpu")


def environment() -> dict:
    return {
        "torch": torch.__version__,
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
        "aer_devices": list(AerSimulator().available_devices()),
    }


def time_ours(circuit, precision: str) -> float:
    start = time.perf_counter()
    state = circuit.run(DTYPES[precision], "cuda")
    probabilities(state[::2]).sum(dtype=torch.float64).item()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def run_aer(circuit, precision: str, device: str, fusion: bool):
    qc = to_qiskit(circuit)
    qc.save_probabilities([0])
    simulator = AerSimulator(method="statevector", device=device, precision=precision, fusion_enable=fusion, enable_truncation=False)
    result = simulator.run(qc, shots=1).result()
    if not result.success:
        raise RuntimeError(result.status)
    return result


def time_aer(circuit, precision: str, device: str, fusion: bool) -> float:
    start = time.perf_counter()
    run_aer(circuit, precision, device, fusion)
    return time.perf_counter() - start


def run_suite(circuits, sizes, backends, precisions, repeats: int = 5, limit_s: float = 20.0) -> dict:
    rows, skipped = [], set()
    for name in circuits:
        for n in sizes:
            circuit = CIRCUITS[name](n)
            for backend in backends:
                for precision in precisions:
                    for fusion in ([None] if backend == "ours" else [True, False]):
                        key = (name, backend, precision, fusion)
                        if key in skipped:
                            continue
                        if backend == "ours":
                            call = lambda: time_ours(circuit, precision)
                        else:
                            device = "GPU" if backend == "aer_gpu" else "CPU"
                            call = lambda: time_aer(circuit, precision, device, fusion)
                        row = {"circuit": name, "n": n, "backend": backend, "precision": precision, "fusion": fusion}
                        if sys.platform == "win32" and backend == "aer_cpu" and precision == "single":
                            rows.append(row | {"seconds": None, "error": "skipped: Aer single precision crashes on Windows"})
                            continue
                        try:
                            warmup = call()
                            seconds = statistics.median(call() for _ in range(repeats)) if warmup < limit_s else warmup
                        except (MemoryError, RuntimeError) as error:
                            skipped.add(key)
                            rows.append(row | {"seconds": None, "error": str(error).splitlines()[0][:200]})
                            continue
                        finally:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        rows.append(row | {"seconds": seconds})
                        print(name, n, backend, precision, fusion, f"{seconds:.4f}", flush=True)
                        if seconds >= limit_s:
                            skipped.add(key)
    return {"environment": environment(), "repeats": repeats, "limit_s": limit_s, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 20, 22, 24, 26, 27, 28, 29])
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    parser.add_argument("--precisions", nargs="+", default=["single", "double"], choices=DTYPES)
    parser.add_argument("--limit", type=float, default=20.0)
    args = parser.parse_args()
    results = run_suite(sorted(CIRCUITS), args.sizes, args.backends, args.precisions, limit_s=args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    render(results, args.out)


if __name__ == "__main__":
    main()
