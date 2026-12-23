import math

import torch

from qsim import gates


def test_gates_unitary():
    matrices = [gates.H, gates.X, gates.Y, gates.Z, gates.S, gates.T, gates.rx(0.3), gates.ry(1.1), gates.rz(2.0), gates.phase(0.7)]
    for u in matrices:
        assert torch.allclose(u.conj().T @ u, torch.eye(2, dtype=torch.complex128), atol=1e-12)
    assert torch.allclose(gates.rx(math.pi), -1j * gates.X, atol=1e-12)
