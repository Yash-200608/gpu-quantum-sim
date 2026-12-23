import torch

SCRATCH_MULTIPLE = 2.0


def required_bytes(n: int, dtype: torch.dtype) -> int:
    return int(2**n * torch.empty(0, dtype=dtype).element_size() * SCRATCH_MULTIPLE)


def zero_state(n: int, dtype: torch.dtype, device: str) -> torch.Tensor:
    if n < 1:
        raise ValueError("need at least one qubit")
    if torch.device(device).type == "cuda":
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if required_bytes(n, dtype) > free:
            raise MemoryError(f"{n} qubits need {required_bytes(n, dtype) / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free")
    state = torch.zeros(2**n, dtype=dtype, device=device)
    state[0] = 1
    return state
