import cmath
import math

import torch


def matrix(rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.complex128)


H = matrix([[1, 1], [1, -1]]) / math.sqrt(2)
X = matrix([[0, 1], [1, 0]])
Y = matrix([[0, -1j], [1j, 0]])
Z = matrix([[1, 0], [0, -1]])
S = matrix([[1, 0], [0, 1j]])
T = matrix([[1, 0], [0, cmath.exp(1j * math.pi / 4)]])


def rx(theta: float) -> torch.Tensor:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return matrix([[c, -1j * s], [-1j * s, c]])


def ry(theta: float) -> torch.Tensor:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return matrix([[c, -s], [s, c]])


def rz(theta: float) -> torch.Tensor:
    return matrix([[cmath.exp(-0.5j * theta), 0], [0, cmath.exp(0.5j * theta)]])


def phase(theta: float) -> torch.Tensor:
    return matrix([[1, 0], [0, cmath.exp(1j * theta)]])
