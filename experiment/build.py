import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Experiment design: Bell pair (system qubit 0) with the logical qubit of the d=3 rotated surface code (qubits 1..9),
CSS vs XZZX. State preparation = grid-embeddable graph state (LC-equivalent) + single-qubit Cliffords; the XZZX version
differs ONLY by extra Hadamards on one checkerboard sublattice (same CZ network)."""
import sys, json, itertools; sys.path.insert(0, f'{REPO}/learnmem_pkg')
import numpy as np, stim, networkx as nx
from learnmem import codes
E0 = [(0, 3), (0, 6), (0, 9), (1, 3), (1, 4), (1, 6), (1, 8), (1, 9), (2, 3), (5, 6), (5, 8), (5, 9), (7, 8)]
OPS = [0, 6, 0]                                    # local complementations E0 -> grid-embeddable graph
def target_stabs(kind):
    tup = codes.rotated_surface(3) if kind == 'css' else codes.xzzx_surface(3)
    (sx, sz), (lxx, lxz), (lzx, lzz) = tup
    def ps(x, z, s='_'): return stim.PauliString(s + ''.join('_XZY'[int(a) | (int(b) << 1)] for a, b in zip(x, z)))
    S = [ps(a, b) for a, b in zip(sx, sz)]
    return S, ps(lxx[0], lxz[0], 'X'), ps(lzx[0], lzz[0], 'Z')
def lc_graph(edges, v):
    G = nx.Graph(); G.add_nodes_from(range(10)); G.add_edges_from(edges); N = list(G.neighbors(v))
    for a, b in itertools.combinations(N, 2):
        if G.has_edge(a, b): G.remove_edge(a, b)
        else: G.add_edge(a, b)
    return sorted(tuple(sorted(e)) for e in G.edges()), N
def graphs():
    gs = [sorted(E0)]; nbs = []
    for v in OPS:
        g, N = lc_graph(gs[-1], v); gs.append(g); nbs.append(N)
    return gs, nbs
def group_equal(c, stabs):
    sim = stim.TableauSimulator(); sim.do(c)
    return [sim.peek_observable_expectation(s) for s in stabs]
def local_layer(kind, conv):
    """single-qubit Clifford layer (stim circuit) applied after the CZs of the final graph"""
    gs, nbs = graphs(); c = stim.Circuit()
    for step in reversed(range(len(OPS))):        # undo LC operations: graph gs[step+1] -> gs[step]
        v = OPS[step]; N = nbs[step]
        a, b = conv
        c.append(a, [v]); c.append(b, N)
    for g, qs in (('X', [5, 7]), ('Z', [6, 9]), ('H', [3, 4, 6, 8, 9])): c.append(g, qs)
    if kind == 'xzzx':
        mask = [i + 1 for i in range(9) if (i // 3 + i % 3) % 2 == 1]; c.append('H', mask)
    return c
def prep_circuit(kind):
    gs, _ = graphs(); final = gs[-1]
    S, XX, ZZ = target_stabs(kind); allS = S + [XX, ZZ]
    for conv in (('SQRT_X_DAG', 'SQRT_Z'), ('SQRT_X', 'SQRT_Z_DAG'), ('SQRT_X', 'SQRT_Z'), ('SQRT_X_DAG', 'SQRT_Z_DAG')):
        c = stim.Circuit(); c.append('RX', range(10))
        for e in final: c.append('CZ', e)
        c += local_layer(kind, conv)
        ex = group_equal(c, allS)
        if all(abs(x) == 1 for x in ex):            # same group up to signs -> fix signs with Paulis
            bad = [i for i, x in enumerate(ex) if x == -1]
            if bad:
                # find Pauli anticommuting exactly with the 'bad' generators (solve over all 4^10 is big: use tableau)
                T = stim.Tableau.from_stabilizers(allS)
                P = stim.PauliString(10)
                for i in bad: P *= T.x_output(i) if False else stim.PauliString(10)
                # generic solver: destabilizers of the canonical tableau anticommute with exactly one stabilizer
                T2 = stim.Tableau.from_stabilizers(allS, allow_redundant=False)
                Pfix = stim.PauliString(10)
                for i in bad:
                    # find destabilizer d_i: anticommutes with stabilizer i only
                    for cand in [T2.x_output(j) for j in range(10)]:
                        pass
                sim = stim.TableauSimulator(); sim.do(c)
                # brute-force over single-qubit Paulis products via linear algebra
                A = np.array([[0 if allS[i].commutes(stim.PauliString('_' * q + p + '_' * (9 - q))) else 1
                               for q in range(10) for p in 'XZ'] for i in range(len(allS))], np.uint8)
                bvec = np.array([1 if i in bad else 0 for i in range(len(allS))], np.uint8)
                sol = solve_gf2(A, bvec)
                fix = ''.join('_XZY'[sol[2 * q] | (sol[2 * q + 1] << 1)] for q in range(10))
                for q, ch in enumerate(fix):
                    if ch != '_': c.append(ch, [q])
            ex = group_equal(c, allS)
            assert all(x == 1 for x in ex), ex
            return c, final, conv
    raise RuntimeError('no convention reproduces the target group')
def solve_gf2(A, b):
    A = A.copy() % 2; b = b.copy() % 2; n, m = A.shape; row = 0; piv = []
    for col in range(m):
        r = next((i for i in range(row, n) if A[i, col]), None)
        if r is None: continue
        A[[row, r]] = A[[r, row]]; b[[row, r]] = b[[r, row]]
        for i in range(n):
            if i != row and A[i, col]: A[i] ^= A[row]; b[i] ^= b[row]
        piv.append(col); row += 1
    x = np.zeros(m, np.uint8)
    for i, col in enumerate(piv): x[col] = b[i]
    assert ((A @ x) % 2 == b).all()
    return x
if __name__ == '__main__':
    for kind in ('css', 'xzzx'):
        c, final, conv = prep_circuit(kind)
        print(kind, 'OK; CZ edges', final, 'conv', conv); print(c)
