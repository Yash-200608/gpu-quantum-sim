from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator

from qsim.circuit import FIXED, PARAMETRIC, Circuit

SUPPORTED = {*FIXED, *PARAMETRIC, "cx", "cz", "cp", "swap", "ccx"}


def to_qiskit(circuit: Circuit) -> QuantumCircuit:
    qc = QuantumCircuit(circuit.n, global_phase=circuit.global_phase)
    for op in circuit.ops:
        if op.name == "unitary":
            qc.append(UnitaryGate(op.matrix.numpy()), list(op.qubits))
        else:
            getattr(qc, op.name)(*op.params, *op.qubits)
    return qc


def from_qiskit(qc: QuantumCircuit) -> Circuit:
    circuit = Circuit(qc.num_qubits, global_phase=float(qc.global_phase))
    for item in qc.data:
        name = item.operation.name
        qubits = [qc.find_bit(q).index for q in item.qubits]
        if name == "unitary" and len(qubits) == 2:
            import torch

            circuit.unitary2q(torch.from_numpy(Operator(item.operation).data.copy()), *qubits)
        elif name in SUPPORTED:
            circuit.add(name, *qubits, params=tuple(float(p) for p in item.operation.params))
        else:
            raise ValueError(f"unsupported gate: {name}")
    return circuit
