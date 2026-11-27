import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
import networkx as nx, itertools, collections, sys, json
sys.path.insert(0, f'{REPO}/experiment')
from sim import load_chip
E0 = [(0, 3), (0, 6), (0, 9), (1, 3), (1, 4), (1, 6), (1, 8), (1, 9), (2, 3), (5, 6), (5, 8), (5, 9), (7, 8)]
def lc(edges, v):
    G = nx.Graph(); G.add_nodes_from(range(10)); G.add_edges_from(edges); N = list(G.neighbors(v))
    for a, b in itertools.combinations(N, 2):
        if G.has_edge(a, b): G.remove_edge(a, b)
        else: G.add_edge(a, b)
    return frozenset(tuple(sorted(e)) for e in G.edges())
start = frozenset(tuple(sorted(e)) for e in E0); seen = {start: []}; q = collections.deque([start])
while q:
    g = q.popleft()
    for v in range(10):
        h = lc(g, v)
        if h not in seen: seen[h] = seen[g] + [v]; q.append(h)
print('LC orbit size', len(seen))
SQ, CZ, avail = load_chip()
H = nx.Graph()
for (a, b), f in CZ.items():
    if f > 0.95: H.add_edge(a, b)
cands = []
for g, ops in seen.items():
    G = nx.Graph(); G.add_nodes_from(range(10)); G.add_edges_from(g)
    if max(dict(G.degree()).values()) > 3: continue
    cyc = nx.minimum_cycle_basis(G); girth = min([len(c) for c in cyc], default=99)
    if girth < 6: continue
    cands.append((len(g), girth, ops, sorted(g)))
cands.sort(); print('candidates (deg<=3, girth>=6):', len(cands))
for c in cands[:10]: print(c)
ok = []
for ne, gi, ops, g in cands:
    G = nx.Graph(); G.add_nodes_from(range(10)); G.add_edges_from(g)
    gm = nx.algorithms.isomorphism.GraphMatcher(H, G)
    if next(gm.subgraph_monomorphisms_iter(), None) is not None: ok.append((ne, gi, ops, g))
print('embeddable in Wukong coupler graph:', len(ok))
for c in ok[:10]: print(c)
json.dump([dict(n_edges=a, girth=b, ops=c, edges=d) for a, b, c, d in ok], open('embeddable_graphs.json', 'w'))
