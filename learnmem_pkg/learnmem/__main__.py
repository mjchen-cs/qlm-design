"""Command line:  python -m learnmem device --T1 260 --T2 145 --e2q 0.0019
                  python -m learnmem code --bb "[[144,12,12]]" --layer --lam 0.3 0.3 0.95
                  python -m learnmem code --random 24 8 --lam 0.6 0.6 0.6
                  python -m learnmem code --surface 5 --xzzx --threshold bias 0.95"""
import argparse, json
from . import codes, calculator

def main():
    p = argparse.ArgumentParser(prog='learnmem'); sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('device'); d.add_argument('--T1', type=float, required=True); d.add_argument('--T2', type=float, required=True)
    d.add_argument('--e2q', type=float); d.add_argument('--t2q', type=float, default=0.05)
    c = sub.add_parser('code')
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument('--bb'); g.add_argument('--random', nargs=2, type=int); g.add_argument('--surface', type=int)
    c.add_argument('--xzzx', action='store_true'); c.add_argument('--layer', action='store_true', help='add the random single-qubit Clifford layer')
    c.add_argument('--lam', nargs=3, type=float); c.add_argument('--threshold', nargs='+'); c.add_argument('--nsig', type=int, default=24)
    a = p.parse_args()
    if a.cmd == 'device':
        print(json.dumps(calculator.device_report(a.T1, a.T2, a.e2q, a.t2q), indent=1, default=str)); return
    if a.bb: tup = codes.bb_code(a.bb)
    elif a.random: tup = codes.random_code(*a.random)
    else: tup = codes.xzzx_surface(a.surface) if a.xzzx else codes.rotated_surface(a.surface)
    if a.layer: tup = codes.random_layer(tup)
    if a.lam: print(json.dumps(calculator.evaluate(tup, tuple(a.lam), nsig=a.nsig), indent=1, default=str))
    if a.threshold:
        fam = 'depol' if a.threshold[0] == 'depol' else (a.threshold[0], float(a.threshold[1]))
        print('threshold', fam, calculator.threshold(tup, fam))

if __name__ == '__main__': main()
