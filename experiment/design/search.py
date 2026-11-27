import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import os as _os_repo; REPO = _os_repo.path.abspath(_os_repo.path.join(_os_repo.path.dirname(_os_repo.path.abspath(__file__)), '..', '..'))  # repository root
import sys, json, itertools, numpy as np, time; sys.path.insert(0,f'{REPO}/experiment/design'); sys.path.insert(0,f'{REPO}/experiment/fit')
from exactsim import *
OPTS = [[], ['H'], ['S'], ['RXP'], ['H', 'S'], ['S', 'H']]          # the 6 single-qubit Cliffords modulo Paulis
MEM = SITE['css9']['memory']
def layer_of(cfg): return {MEM[i]: OPTS[c] for i, c in enumerate(cfg) if c}
def score(cfg, codes=('zh40', 'zh50', 'zh60'), **kw):
    Gs = [G_code('css9', c, layer=layer_of(cfg), **kw) for c in codes]
    return float(np.mean([np.log(np.clip(G, 1e-6, None)).sum() / 4 for G in Gs])), Gs
