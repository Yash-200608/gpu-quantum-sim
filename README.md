# qsim

A state-vector quantum circuit simulator written from scratch on PyTorch CUDA tensors.

![Python](https://img.shields.io/badge/python-3.12-blue) ![Tests](https://img.shields.io/badge/tests-121%20passing-brightgreen) ![License](https://img.shields.io/badge/license-TBD-lightgrey)

![A Bell pair and a 24-qubit GHZ state](docs/demo.gif)

## Features

- Own gate kernels: single-qubit, controlled, two-qubit, diagonal and swap. No cuQuantum
- complex64 and complex128
- Gates: `h x y z s t rx ry rz p cx cz cp swap ccx` and arbitrary two-qubit unitaries
- Seeded sampling and Pauli expectation values
- Conversion to and from Qiskit
- Refuses a circuit that will not fit in GPU memory before allocating it
- Benchmark script against Qiskit Aer on CPU and GPU

## Architecture

```mermaid
flowchart LR
    A[Circuit<br/>list of gates] --> B[Index-stride kernels<br/>on a flat state tensor]
    B --> C[Probabilities]
    B --> D[Samples]
    B --> E[Expectations]
    Q[Qiskit circuit] <--> A
```

Qubit 0 is the least significant bit, as in Qiskit.

## Quickstart

Needs [uv](https://docs.astral.sh/uv/), Python 3.12 and, for `device="cuda"`, an NVIDIA GPU. PyTorch comes from the CUDA 12.6 index.

```bash
uv sync
uv run pytest
```

## Usage

```python
from qsim.circuit import Circuit
from qsim.measure import expectation, sample

state = Circuit(2).h(0).cx(0, 1).run(device="cuda")
print(sample(state, shots=1000, seed=1))
print(expectation(state, "ZZ"))
```

```
{'00': 487, '11': 513}
0.9999999403953552
```

`run` defaults to `dtype=torch.complex64` and `device="cuda"`. `qsim.qiskit_bridge` provides `to_qiskit` and `from_qiskit`.

## Memory

The simulator budgets twice the state size. On a 12 GB card it has run 29 qubits at complex64 and 28 at complex128.

## Benchmarks

RTX 3060 12 GB under WSL2, qiskit-aer 0.18.4. Median seconds of 5 runs; for Aer the faster of fusion on and off. Full tables and plots: [`reports/benchmarks.md`](reports/benchmarks.md).

![Run time of qsim against Qiskit Aer](docs/speed.png)

| Circuit | Qubits, precision | qsim | Aer CPU | Aer GPU |
|---|---|---|---|---|
| GHZ | 29, single | 1.43 | 4.91 | 0.69 |
| QFT | 29, single | 5.70 | 31.85 | 13.23 |
| Random | 29, single | 13.90 | 31.62 | 15.26 |
| GHZ | 28, double | 1.30 | 3.60 | 0.58 |
| QFT | 28, double | 5.21 | 25.96 | 4.45 |
| Random | 28, double | 12.79 | 18.11 | 5.75 |

Against Aer GPU, qsim is faster on QFT and random circuits in single precision, about twice as slow on GHZ, and slower in double precision, by more than twice on random circuits. These are three circuit families on one machine, so they say nothing general.

```bash
uv run python -m bench.run_bench
```

| Option | Default |
|---|---|
| `--sizes` | 16 20 22 24 26 27 28 29 |
| `--backends` | `ours aer_cpu aer_gpu` |
| `--precisions` | `single double` |
| `--limit` | 20 seconds; a circuit stops growing after exceeding it |
| `--out` | `reports` |

It runs QFT, GHZ and random circuits and writes `results.json`, `benchmarks.md` and plots. Aer's qubit truncation is turned off so both sides simulate the whole circuit.

Aer GPU packages are Linux only. To compare all three, run inside Linux or WSL2 with `qiskit-aer-gpu` installed (tested with 0.18.4). `uv sync` installs the CPU-only `qiskit-aer`. On Windows the script skips Aer CPU in single precision, which crashes there.

## Tests

`uv run pytest` compares random circuits with Qiskit's `Statevector`: maximum amplitude error below 1e-10 at complex128, infidelity below 1e-5 at complex64. GPU cases need a CUDA device.

## Project structure

```
src/qsim/   gates.py  circuit.py  state.py  apply.py  measure.py  qiskit_bridge.py
bench/      circuits.py  run_bench.py  plot.py
tests/
reports/
```

## Roadmap

- [x] Kernels, circuits, validation against Qiskit, measurement, memory checks
- [x] Benchmarks against Qiskit Aer
- [ ] Faster double precision
- [ ] Gate fusion
- [ ] 30 qubits through chunked updates

No noise simulation or gradients.

## License

To be decided.
