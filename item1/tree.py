import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Tree encoding circuits (tree tensor network codes). Branching b: each node applies a random Clifford on b qubits:
input = 1 leg from the parent + (b-1) injected qubits (logical or ancilla |0>); outputs = b legs to children.
The root has b injected qubits. Depth L -> m = b^L physical qubits; number of injected qubits = m."""
import numpy as np, stim
def tree_tableau(b, L, rng):
    """build the encoding as a stim tableau on m = b^L qubits; returns tableau and list of injected-qubit positions by level"""
    m = b ** L; T = stim.Tableau(m); levels = []
    # node at level l (0 = root) covering block of size b^(L-l); its qubits: start of each child sub-block
    # the parent leg arrives on the first qubit of the block; injected qubits sit on the first qubits of the other child blocks
    for l in range(L):
        size = b ** (L - l); child = size // b; inj = []
        for start in range(0, m, size):
            qs = [start + j * child for j in range(b)]
            T.append(stim.Tableau.random(b), qs)
            inj += qs if l == 0 else qs[1:]
        levels.append(inj)
    # note: gates must be applied root first; stim.append composes later gates after earlier ones, which is what we want
    return T, levels
