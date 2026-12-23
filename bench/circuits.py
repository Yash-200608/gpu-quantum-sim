import math

from qsim.circuit import Circuit, random_circuit


def qft(n: int) -> Circuit:
    circuit = Circuit(n)
    for target in reversed(range(n)):
        circuit.h(target)
        for control in reversed(range(target)):
            circuit.cp(math.pi / 2 ** (target - control), control, target)
    for q in range(n // 2):
        circuit.swap(q, n - 1 - q)
    return circuit


def ghz(n: int) -> Circuit:
    circuit = Circuit(n).h(0)
    for q in range(n - 1):
        circuit.cx(q, q + 1)
    return circuit


CIRCUITS = {"qft": qft, "ghz": ghz, "random": lambda n: random_circuit(n, depth=8, seed=7)}
