import pytest
import torch

from qsim import gates
from qsim.apply import apply_1q, apply_2q, apply_controlled, apply_diagonal, apply_swap
from qsim.state import zero_state

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_peak_memory_within_stated_multiple_of_state():
    n = 24
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    state = zero_state(n, torch.complex64, "cuda")
    apply_1q(state, gates.H, 23)
    apply_controlled(state, gates.X, (23,), 0)
    apply_diagonal(state, torch.tensor([1, 1j], dtype=torch.complex128), [5])
    apply_swap(state, 0, 23)
    apply_2q(state, torch.eye(4, dtype=torch.complex128), 3, 20)
    peak = torch.cuda.max_memory_allocated() - base
    assert peak <= 2.01 * 8 * 2**n


@cuda
def test_too_large_n_raises_before_allocating():
    before = torch.cuda.memory_allocated()
    with pytest.raises(MemoryError):
        zero_state(34, torch.complex64, "cuda")
    assert torch.cuda.memory_allocated() == before
