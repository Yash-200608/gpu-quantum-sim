import pytest
import torch

from qsim import gates
from qsim.apply import apply_1q, apply_2q, apply_controlled, apply_diagonal, apply_swap
from qsim.state import zero_state

C = torch.complex128


def random_state(n, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(2**n, dtype=C, generator=g)
    return (v / v.norm()).to(device)


def random_unitary(dim, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(dim, dim, dtype=C, generator=g))[0]


def embed(n, u, targets, controls=()):
    full = torch.zeros(2**n, 2**n, dtype=C)
    for col in range(2**n):
        if not all(col >> c & 1 for c in controls):
            full[col, col] = 1
            continue
        inner = sum((col >> q & 1) << i for i, q in enumerate(targets))
        for row_inner in range(2 ** len(targets)):
            row = col
            for i, q in enumerate(targets):
                row = row & ~(1 << q) | ((row_inner >> i & 1) << q)
            full[row, col] = u[row_inner, inner]
    return full


@pytest.mark.parametrize("target", range(5))
def test_x_on_each_qubit_sets_expected_index(device, target):
    state = apply_1q(zero_state(5, C, device), gates.X, target)
    assert state.abs().argmax().item() == 2**target


@pytest.mark.parametrize("n", [1, 2, 4, 6])
def test_matches_kronecker_product(device, n):
    for target in range(n):
        u, state = random_unitary(2, target), random_state(n, device)
        expected = embed(n, u, [target]).to(device) @ state
        assert torch.allclose(apply_1q(state.clone(), u, target), expected, atol=1e-12)


def test_norm_preserved(device):
    state = random_state(10, device)
    for q in range(10):
        apply_1q(state, random_unitary(2, q), q)
    assert abs(state.norm().item() - 1) < 1e-12


@pytest.mark.parametrize("controls,target", [((0,), 3), ((4,), 1), ((2,), 0), ((1, 3), 2), ((4, 0), 2)])
def test_controlled_matches_dense(device, controls, target):
    u, state = random_unitary(2, 7), random_state(5, device)
    expected = embed(5, u, [target], controls).to(device) @ state
    assert torch.allclose(apply_controlled(state.clone(), u, controls, target), expected, atol=1e-12)


@pytest.mark.parametrize("q0,q1", [(0, 1), (1, 0), (0, 4), (4, 1), (3, 2)])
def test_nonadjacent_and_reversed_qubit_order(device, q0, q1):
    u, state = random_unitary(4, 3), random_state(5, device)
    expected = embed(5, u, [q0, q1]).to(device) @ state
    assert torch.allclose(apply_2q(state.clone(), u, q0, q1), expected, atol=1e-12)
    swap = torch.tensor([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=C)
    assert torch.allclose(apply_swap(state.clone(), q0, q1), embed(5, swap, [q0, q1]).to(device) @ state, atol=1e-12)


@pytest.mark.parametrize("qubits", [[2], [3, 0], [0, 4, 2]])
def test_diagonal_equals_dense(device, qubits):
    phases = torch.exp(1j * torch.arange(2 ** len(qubits), dtype=torch.float64))
    state = random_state(5, device)
    expected = embed(5, torch.diag(phases), qubits).to(device) @ state
    assert torch.allclose(apply_diagonal(state.clone(), phases, qubits), expected, atol=1e-12)


@pytest.mark.parametrize("call", [
    lambda s: apply_1q(s, gates.X, 3),
    lambda s: apply_1q(s, gates.X, -1),
    lambda s: apply_controlled(s, gates.X, (1,), 1),
    lambda s: apply_2q(s, torch.eye(4, dtype=C), 2, 2),
])
def test_invalid_or_repeated_qubit_raises(call):
    with pytest.raises(ValueError):
        call(zero_state(3, C, "cpu"))
