import pytest
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qsim.circuit import Circuit, random_circuit
from qsim.qiskit_bridge import from_qiskit, to_qiskit

CASES = [(n, seed) for n in (1, 2, 5, 11, 20) for seed in (0, 1)]


def reference(circuit):
    return torch.from_numpy(Statevector(to_qiskit(circuit)).data.copy())


@pytest.mark.parametrize("n,seed", CASES)
def test_complex128_max_abs_error_below_1e_10(device, n, seed):
    circuit = random_circuit(n, depth=8, seed=seed)
    state = circuit.run(torch.complex128, device).cpu()
    assert (state - reference(circuit)).abs().max().item() < 1e-10


@pytest.mark.parametrize("n,seed", CASES)
def test_complex64_infidelity_below_1e_5(device, n, seed):
    circuit = random_circuit(n, depth=8, seed=seed)
    state = circuit.run(torch.complex64, device).cpu().to(torch.complex128)
    fidelity = torch.vdot(reference(circuit), state).abs().item() ** 2 / state.norm().item() ** 2
    assert 1 - fidelity < 1e-5


def test_global_phase_handled():
    qc = QuantumCircuit(2, global_phase=0.9)
    qc.h(0)
    qc.cx(0, 1)
    state = from_qiskit(qc).run(torch.complex128, "cpu")
    assert torch.allclose(state, torch.from_numpy(Statevector(qc).data.copy()), atol=1e-12)


def test_unsupported_gate_raises():
    qc = QuantumCircuit(2)
    qc.iswap(0, 1)
    with pytest.raises(ValueError, match="iswap"):
        from_qiskit(qc)
