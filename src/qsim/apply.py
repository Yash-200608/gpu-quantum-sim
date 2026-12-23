import itertools

import torch


def num_qubits(state: torch.Tensor) -> int:
    return state.numel().bit_length() - 1


def _check(state: torch.Tensor, qubits) -> None:
    n = num_qubits(state)
    if len(set(qubits)) != len(qubits) or any(q < 0 or q >= n for q in qubits):
        raise ValueError(f"invalid or repeated qubits {tuple(qubits)} for {n} qubits")


def _blocks(state: torch.Tensor, qubits) -> list[torch.Tensor]:
    order = sorted(qubits, reverse=True)
    shape, above = [], num_qubits(state)
    for q in order:
        shape += [2 ** (above - q - 1), 2]
        above = q
    view = state.view(*shape, 2**above)
    blocks = []
    for m in range(2 ** len(qubits)):
        index = [slice(None)] * view.dim()
        for i, q in enumerate(qubits):
            index[2 * order.index(q) + 1] = m >> i & 1
        blocks.append(view[tuple(index)])
    return blocks


def _mix(a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> None:
    (u00, u01), (u10, u11) = u.tolist()
    old = a.clone()
    a.mul_(u00).add_(b, alpha=u01)
    b.mul_(u11).add_(old, alpha=u10)


def apply_1q(state: torch.Tensor, u: torch.Tensor, target: int) -> torch.Tensor:
    _check(state, [target])
    _mix(*_blocks(state, [target]), u)
    return state


def apply_controlled(state: torch.Tensor, u: torch.Tensor, controls, target: int) -> torch.Tensor:
    qubits = [target, *controls]
    _check(state, qubits)
    blocks = _blocks(state, qubits)
    on = sum(1 << i for i in range(1, len(qubits)))
    _mix(blocks[on], blocks[on | 1], u)
    return state


def apply_2q(state: torch.Tensor, u: torch.Tensor, q0: int, q1: int) -> torch.Tensor:
    _check(state, [q0, q1])
    blocks = _blocks(state, [q0, q1])
    old = [b.clone() for b in blocks]
    rows = u.tolist()
    for i, block in enumerate(blocks):
        block.copy_(old[0]).mul_(rows[i][0])
        for j in (1, 2, 3):
            block.add_(old[j], alpha=rows[i][j])
    return state


def apply_swap(state: torch.Tensor, q0: int, q1: int) -> torch.Tensor:
    _check(state, [q0, q1])
    blocks = _blocks(state, [q0, q1])
    old = blocks[1].clone()
    blocks[1].copy_(blocks[2])
    blocks[2].copy_(old)
    return state


def apply_diagonal(state: torch.Tensor, phases: torch.Tensor, qubits) -> torch.Tensor:
    _check(state, qubits)
    if phases.numel() != 2 ** len(qubits):
        raise ValueError("phases must have 2**len(qubits) entries")
    for block, value in zip(_blocks(state, qubits), phases.tolist()):
        if value != 1:
            block.mul_(value)
    return state
