import math

import torch

from qsim.circuit import Circuit


def test_bell_and_ghz(device):
    for n in (2, 5):
        circuit = Circuit(n).h(0)
        for q in range(n - 1):
            circuit.cx(q, q + 1)
        state = circuit.run(torch.complex128, device)
        expected = torch.zeros(2**n, dtype=torch.complex128, device=device)
        expected[0] = expected[-1] = 1 / math.sqrt(2)
        assert torch.allclose(state, expected, atol=1e-12)
