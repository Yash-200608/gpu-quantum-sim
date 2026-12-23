import math
import random
from dataclasses import dataclass, field

import torch

from qsim import gates
from qsim.apply import apply_1q, apply_2q, apply_controlled, apply_diagonal, apply_swap
from qsim.state import zero_state

FIXED = {"h": gates.H, "x": gates.X, "y": gates.Y, "z": gates.Z, "s": gates.S, "t": gates.T}
PARAMETRIC = {"rx": gates.rx, "ry": gates.ry, "rz": gates.rz, "p": gates.phase}
DIAGONAL = {"z", "s", "t", "rz", "p"}


@dataclass(frozen=True)
class Op:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()
    matrix: torch.Tensor | None = None


@dataclass
class Circuit:
    n: int
    ops: list[Op] = field(default_factory=list)
    global_phase: float = 0.0

    def add(self, name: str, *qubits: int, params: tuple = (), matrix: torch.Tensor | None = None) -> "Circuit":
        if len(set(qubits)) != len(qubits) or any(q < 0 or q >= self.n for q in qubits):
            raise ValueError(f"invalid or repeated qubits {qubits} for {self.n} qubits")
        self.ops.append(Op(name, qubits, tuple(params), matrix))
        return self

    def h(self, q):
        return self.add("h", q)

    def x(self, q):
        return self.add("x", q)

    def y(self, q):
        return self.add("y", q)

    def z(self, q):
        return self.add("z", q)

    def s(self, q):
        return self.add("s", q)

    def t(self, q):
        return self.add("t", q)

    def rx(self, theta, q):
        return self.add("rx", q, params=(theta,))

    def ry(self, theta, q):
        return self.add("ry", q, params=(theta,))

    def rz(self, theta, q):
        return self.add("rz", q, params=(theta,))

    def p(self, theta, q):
        return self.add("p", q, params=(theta,))

    def cx(self, control, target):
        return self.add("cx", control, target)

    def cz(self, control, target):
        return self.add("cz", control, target)

    def cp(self, theta, control, target):
        return self.add("cp", control, target, params=(theta,))

    def swap(self, a, b):
        return self.add("swap", a, b)

    def ccx(self, a, b, target):
        return self.add("ccx", a, b, target)

    def unitary2q(self, u, q0, q1):
        return self.add("unitary", q0, q1, matrix=u)

    def run(self, dtype: torch.dtype = torch.complex64, device: str = "cuda") -> torch.Tensor:
        state = zero_state(self.n, dtype, device)
        for op in self.ops:
            _apply(state, op)
        if self.global_phase:
            state.mul_(complex(math.cos(self.global_phase), math.sin(self.global_phase)))
        return state


def _apply(state: torch.Tensor, op: Op) -> None:
    name, qubits = op.name, op.qubits
    if name in FIXED or name in PARAMETRIC:
        u = FIXED[name] if name in FIXED else PARAMETRIC[name](*op.params)
        if name in DIAGONAL:
            apply_diagonal(state, u.diagonal(), qubits)
        else:
            apply_1q(state, u, qubits[0])
    elif name in ("cx", "ccx"):
        apply_controlled(state, gates.X, qubits[:-1], qubits[-1])
    elif name in ("cz", "cp"):
        theta = math.pi if name == "cz" else op.params[0]
        phases = torch.ones(4, dtype=torch.complex128)
        phases[3] = complex(math.cos(theta), math.sin(theta))
        apply_diagonal(state, phases, qubits)
    elif name == "swap":
        apply_swap(state, *qubits)
    else:
        apply_2q(state, op.matrix, *qubits)


def random_circuit(n: int, depth: int, seed: int) -> Circuit:
    draw, circuit = random.Random(seed), Circuit(n)
    for _ in range(depth):
        for q in range(n):
            name = draw.choice([*FIXED, *PARAMETRIC])
            circuit.add(name, q, params=(draw.uniform(0, math.tau),) if name in PARAMETRIC else ())
        order = draw.sample(range(n), n)
        while len(order) >= 2:
            a, b = order.pop(), order.pop()
            name = draw.choice(["cx", "cz", "cp", "swap"] + (["ccx"] if order else []))
            if name == "ccx":
                circuit.ccx(a, b, order.pop())
            else:
                circuit.add(name, a, b, params=(draw.uniform(0, math.tau),) if name == "cp" else ())
    return circuit
