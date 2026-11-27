import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import sys, json, numpy as np, time; sys.path.insert(0,f'{REPO}/experiment/design')
from multiprocessing import Pool
from search import *
def J(cfg): return score(cfg, codes=('zh50',))[0]
def descend(start, seed):
    rng = np.random.default_rng(seed); cfg = list(start); best = J(cfg); improved = True; n = 1
    while improved:
        improved = False
        for i in rng.permutation(9):
            for c in range(6):
                if c == cfg[i]: continue
                t = cfg.copy(); t[i] = c; s = J(t); n += 1
                if s > best + 1e-9: best, cfg, improved = s, t, True
    return best, cfg, n
if __name__ == '__main__':
    css = [0]*9; xz = [0,1,0,1,0,1,0,1,0]; xz2 = [0,0,1,1,0,0,0,1,1]
    rng = np.random.default_rng(1); starts = [css, xz, xz2] + [list(rng.integers(0, 6, 9)) for _ in range(29)]
    t = time.time()
    with Pool(8) as p: res = p.starmap(descend, [(s, i) for i, s in enumerate(starts)])
    res.sort(key=lambda r: -r[0])
    print('time', round(time.time() - t), 's; evals', sum(r[2] for r in res))
    for b, c, n in res[:10]: print(round(b, 4), c)
    print('start CSS ->', [r for r in res if True][0][0], ' J(css)', J(css), ' J(xzzx)', J(xz), ' J(xzzx alt)', J(xz2))
    json.dump([(b, [int(x) for x in c]) for b, c, n in res], open('search_zh50.json', 'w'))
