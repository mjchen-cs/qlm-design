import os as _os_cwd
if __name__ == '__main__': _os_cwd.chdir(_os_cwd.path.dirname(_os_cwd.path.abspath(__file__)))  # run next to own data files
import itertools, numpy as np, stim, time
from smallr import *
import exact_codes as ex
def all_letters(c):
    out=[]
    for bits in itertools.product([0,1],repeat=2*c.k):
        b=np.array(bits[:c.k],bool); cc=np.array(bits[c.k:],bool); z0=np.zeros((1,c.LXx.shape[1]),np.uint64)
        out.append((np.bitwise_xor.reduce(np.vstack([c.LXx[b],c.LZx[cc],z0]),0), np.bitwise_xor.reduce(np.vstack([c.LXz[b],c.LZz[cc],z0]),0)))
    return out
worst=0
for m,k in [(4,2),(6,3),(8,4),(10,5),(9,3)]:
    for t in range(3):
        T=stim.Tableau.random(m); tup=from_stim_tableau(T,k); c=make(tup); c.prepare(all_letters(c))
        for lam in [(0.6,0.6,0.6),(0.7,0.5,0.8)]:
            a=c.mu(lam)[0]; b=ex.metrics(ex.joint_table(*ex.code_from_tableau(T,k),lam),k)["mu"]; worst=max(worst,abs(a-b))
print("smallr vs exact (all letters), max |dmu|:",worst)
# concatenation sanity: [[4,2,2]] o [[4,2,2]] vs exact joint-table method
c422=from_strings(["XXXX","ZZZZ"]); cc=concatenate(c422,c422); C=make(cc); C.prepare(all_letters(C))
(sx,sz),(lxx,lxz),(lzx,lzz)=cc; m=sx.shape[1]
tos=lambda x,z: stim.PauliString("".join("_XZY"[a+2*b] for a,b in zip(x,z)))
st=[tos(a,b) for a,b in zip(sx,sz)]; LX=[tos(a,b) for a,b in zip(lxx,lxz)]; LZ=[tos(a,b) for a,b in zip(lzx,lzz)]
print("[[16,4]] concat: smallr", C.mu(depol(0.62))[0], " exact", ex.metrics(ex.joint_table(st,LX,LZ,depol(0.62)),4)["mu"])
# NC value check: [[32,20,4]] threshold 0.580 (sampled letters)
G=[[1]*32]+[[(j>>i)&1 for j in range(32)] for i in range(5)]
rm=from_strings(["".join("X" if v else "_" for v in g) for g in G]+["".join("Z" if v else "_" for v in g) for g in G])
c=make(rm); t=time.time(); c.prepare(c.letters(400)); print("[[32,20,4]] eta*:", threshold(c,depol), f"({time.time()-t:.1f}s)  NC: 0.580")
