import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""1D brickwork encoding circuits: random 2-qubit Cliffords, depth d, open chain.
Data (logical) qubits at evenly spaced positions, ancillas (|0>, stabilizer Z) elsewhere."""
import numpy as np, stim
def data_positions(m, k):
    return sorted(set(int(round((i + 0.5) * m / k - 0.5)) for i in range(k)))
def brickwork_tableau(m, d, rng):
    T = stim.Tableau(m)
    for t in range(d):
        for i in range(t % 2, m - 1, 2):
            T.append(stim.Tableau.random(2), [i, i + 1])
    return T
def code_from_positions(T, data):
    m = len(T); anc = [j for j in range(m) if j not in set(data)]
    def xz(p):
        a = np.array([p[i] for i in range(m)]); return ((a == 1) | (a == 2)).astype(np.uint8), ((a == 2) | (a == 3)).astype(np.uint8)
    st = lambda L: (np.array([a for a, b in L]).reshape(len(L), m), np.array([b for a, b in L]).reshape(len(L), m))
    return st([xz(T.z_output(j)) for j in anc]), st([xz(T.x_output(j)) for j in data]), st([xz(T.z_output(j)) for j in data])
