import torch

from qsim import gates
from qsim.apply import apply_1q, num_qubits

CHUNK = 2**22


def probabilities(state: torch.Tensor) -> torch.Tensor:
    return state.real.square() + state.imag.square()


def sample(state: torch.Tensor, shots: int, seed: int) -> dict[str, int]:
    n = num_qubits(state)
    pieces = state.split(CHUNK)
    totals = torch.stack([probabilities(p).sum(dtype=torch.float64) for p in pieces]).cpu()
    cumulative = totals.cumsum(0)
    draws = torch.rand(shots, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)) * cumulative[-1]
    which = torch.searchsorted(cumulative, draws, right=True).clamp(max=len(pieces) - 1)
    counts: dict[str, int] = {}
    for chunk in which.unique().tolist():
        inner = probabilities(pieces[chunk]).to(torch.float64).cumsum(0)
        offset = cumulative[chunk] - totals[chunk]
        local = (draws[which == chunk] - offset).to(state.device)
        found = torch.searchsorted(inner, local, right=True).clamp(max=inner.numel() - 1)
        values, times = found.unique(return_counts=True)
        for value, count in zip(values.tolist(), times.tolist()):
            counts[format(chunk * CHUNK + value, f"0{n}b")] = count
    return counts


def expectation(state: torch.Tensor, pauli: str) -> float:
    n = num_qubits(state)
    if len(pauli) != n or set(pauli) - set("IXYZ"):
        raise ValueError(f"pauli string must have {n} characters from IXYZ")
    applied = state.clone()
    matrices = {"X": gates.X, "Y": gates.Y, "Z": gates.Z}
    for qubit, letter in enumerate(reversed(pauli)):
        if letter != "I":
            apply_1q(applied, matrices[letter], qubit)
    return torch.vdot(state, applied).real.item()
