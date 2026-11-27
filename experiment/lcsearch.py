import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
"""Find a graph LC-equivalent to the CSS-surface Bell-state graph that embeds in a square grid (max degree 4, planar grid subgraph)."""
import networkx as nx, itertools, collections
E0 = [(0, 3), (0, 6), (0, 9), (1, 3), (1, 4), (1, 6), (1, 8), (1, 9), (2, 3), (5, 6), (5, 8), (5, 9), (7, 8)]
def lc(edges, v):
    G = nx.Graph(); G.add_nodes_from(range(10)); G.add_edges_from(edges)
    N = list(G.neighbors(v))
    for a, b in itertools.combinations(N, 2):
        if G.has_edge(a, b): G.remove_edge(a, b)
        else: G.add_edge(a, b)
    return frozenset(tuple(sorted(e)) for e in G.edges())
grid = nx.grid_2d_graph(4, 4)
def embeds(edges):
    G = nx.Graph(); G.add_nodes_from(range(10)); G.add_edges_from(edges)
    if max(dict(G.degree()).values()) > 4: return None
    gm = nx.algorithms.isomorphism.GraphMatcher(grid, G)
    for m in gm.subgraph_monomorphisms_iter(): return m
    return None
start = frozenset(tuple(sorted(e)) for e in E0)
seen = {start: []}; q = collections.deque([start]); found = []
while q and len(seen) < 200000:
    g = q.popleft()
    if len(g) <= 13:
        m = embeds(g)
        if m is not None:
            found.append((len(g), seen[g], sorted(g), m))
            if len(found) >= 5: break
    for v in range(10):
        h = lc(g, v)
        if h not in seen:
            seen[h] = seen[g] + [v]; q.append(h)
print('explored', len(seen))
for f in found: print(f[0], 'ops', f[1], 'edges', f[2])
