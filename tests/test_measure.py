import pytest
import torch
from qiskit.quantum_info import SparsePauliOp, Statevector

from qsim.circuit import Circuit, random_circuit
from qsim.measure import expectation, probabilities, sample
from qsim.qiskit_bridge import to_qiskit


def test_sampling_frequencies_within_tolerance(device):
    state = Circuit(1).ry(1.0471975511965976, 0).run(torch.complex64, device)
    counts = sample(state, shots=100_000, seed=1)
    assert abs(counts["1"] / 100_000 - 0.25) < 0.01
    assert counts == sample(state, shots=100_000, seed=1)


def test_bitstring_order_matches_qiskit(device):
    state = Circuit(3).x(0).run(torch.complex128, device)
    assert sample(state, shots=10, seed=0) == {"001": 10}
    assert probabilities(state).argmax().item() == 1


@pytest.mark.parametrize("pauli", ["ZIIII", "IIXII", "XYZIX", "YYIIZ", "IIIII"])
def test_expectation_matches_qiskit(device, pauli):
    circuit = random_circuit(5, depth=6, seed=4)
    want = Statevector(to_qiskit(circuit)).expectation_value(SparsePauliOp(pauli)).real
    assert abs(expectation(circuit.run(torch.complex128, device), pauli) - want) < 1e-10


def test_expectation_leaves_state_unchanged():
    state = random_circuit(4, depth=3, seed=1).run(torch.complex128, "cpu")
    before = state.clone()
    expectation(state, "XYXY")
    assert torch.equal(state, before)


def test_bad_pauli_string_raises():
    state = Circuit(2).run(torch.complex64, "cpu")
    for bad in ("Z", "ZQ"):
        with pytest.raises(ValueError):
            expectation(state, bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sampling_above_2pow24_states():
    state = Circuit(25).x(24).x(0).run(torch.complex64, "cuda")
    assert sample(state, shots=50, seed=0) == {"1" + "0" * 23 + "1": 50}
