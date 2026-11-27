import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..'))  # repository root
"""Route the graph-state CZ network onto the Wukong coupler graph (degree <= 3, girth 6) with SWAPs.
Returns a gate list on PHYSICAL positions: ('CZ', a, b) / ('SWAP', a, b); logical->physical placement evolves."""
import sys, json, itertools; sys.path.insert(0, f'{REPO}/experiment')
import numpy as np, networkx as nx
from sim import load_chip
def coupler_graph(CZ, avail, fmin=0.95):
    H = nx.Graph()
    for (a, b), f in CZ.items():
        if a in avail and b in avail and f >= fmin: H.add_edge(a, b, w=-np.log(f))
    return H
def route(edges, place, H):
    """place: logical -> physical (dict). Greedy: for each CZ move logical a toward b by SWAPs."""
    place = dict(place); ops = []
    for a, b in edges:
        pa, pb = place[a], place[b]
        path = nx.shortest_path(H, pa, pb, weight='w')
        while len(path) > 2:                       # move a one step along the path
            nxt = path[1]; inv = {v: k for k, v in place.items()}
            ops.append(('SWAP', path[0], nxt))
            if nxt in inv: place[inv[nxt]] = path[0]
            place[a] = nxt; path = path[1:]
        ops.append(('CZ', place[a], place[b]))
    return ops, place
def cost(ops, CZ):
    c = 0.0
    for g, p, q in ops:
        f = CZ[tuple(sorted((p, q)))]; c += (3 if g == 'SWAP' else 1) * -np.log(f)
    return c
def search(edges, SQ, CZ, avail, trials=4000, seed=0):
    H = coupler_graph(CZ, avail); rng = np.random.default_rng(seed); best = None
    T = nx.Graph(); T.add_nodes_from(range(10)); T.add_edges_from(edges)
    nodes = list(H.nodes()); 
    for tr in range(trials):
        # grow a placement by BFS from a random start, mapping logical BFS order onto physical BFS neighbourhood
        start = nodes[rng.integers(len(nodes))]; order = list(nx.bfs_tree(T, int(rng.integers(10))).nodes())
        place = {}; used = set()
        ok = True
        for v in order:
            nb = [place[u] for u in T.neighbors(v) if u in place]
            if not nb: cand = [start] if start not in used else [n for n in nodes if n not in used]
            else:
                cand = [n for n in H.neighbors(nb[0]) if n not in used] or \
                       [n for n in nx.single_source_shortest_path_length(H, nb[0], cutoff=3) if n not in used]
            if not cand: ok = False; break
            p = cand[rng.integers(len(cand))]; place[v] = p; used.add(p)
        if not ok: continue
        ro = [SQ[place[i]]['readout_fidelity'] or 0.5 for i in range(10)]
        if min(ro) < 0.88: continue
        order_e = list(edges); rng.shuffle(order_e)
        ops, final = route(order_e, place, H)
        c = cost(ops, CZ) - 0.5 * sum(np.log(ro))
        if best is None or c < best[0]: best = (c, place, ops, order_e)
    return best
if __name__ == '__main__':
    from build import prep_circuit
    SQ, CZ, avail = load_chip(); _, edges, _ = prep_circuit('css')
    best = search(edges, SQ, CZ, avail)
    c, place, ops, order_e = best
    nsw = sum(g == 'SWAP' for g, _, _ in ops); ncz = sum(g == 'CZ' for g, _, _ in ops)
    print('cost', round(c, 3), 'placement', place, 'SWAPs', nsw, 'CZ', ncz, 'total 2q gates (encode)', ncz + 3 * nsw)
    print([ (g, p, q, CZ[tuple(sorted((p, q)))]) for g, p, q in ops])
    print('readout', [SQ[place[i]]['readout_fidelity'] for i in range(10)])
    json.dump(dict(place={str(k): int(v) for k, v in place.items()}, ops=[(g, int(p), int(q)) for g, p, q in ops], order=order_e), open('route_best.json', 'w'))
