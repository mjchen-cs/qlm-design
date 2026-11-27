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

def alltoall_tableau(m, d, rng):
    """d layers of random 2-qubit Cliffords on random disjoint pairs (all-to-all connectivity)"""
    T = stim.Tableau(m)
    for t in range(d):
        perm = rng.permutation(m)
        for i in range(0, m - 1, 2): T.append(stim.Tableau.random(2), [int(perm[i]), int(perm[i + 1])])
    return T
def grid_tableau(m, d, rng):
    """2D nearest-neighbour brickwork on an L x W grid (m = L W), cycling through the four bond classes"""
    W = int(np.floor(np.sqrt(m)))
    while m % W: W -= 1
    L = m // W; idx = lambda x, y: x * W + y; T = stim.Tableau(m)
    for t in range(d):
        dirn, par = (t % 4) // 2, t % 2
        pairs = ([(idx(x, y), idx(x, y + 1)) for x in range(L) for y in range(par, W - 1, 2)] if dirn == 0
                 else [(idx(x, y), idx(x + 1, y)) for y in range(W) for x in range(par, L - 1, 2)])
        for a, b in pairs: T.append(stim.Tableau.random(2), [a, b])
    return T
