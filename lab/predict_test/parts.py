import os; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from bench import *; import sys
from multiprocessing import Pool
src=open('/tmp/audit/gramlab/system/nodes.py',encoding='utf-8').read()
def variant(*rep):
    s=src
    for a,b in rep: assert s.count(a)==1,a; s=s.replace(a,b)
    g={'__name__':'v'}; exec(s,g); return g['Nodes']
N=variant()
RND=variant(("o = np.argsort(-s); S =","o = self.g.permutation(p); S ="))          # columns at random
NOINH=variant(("out.append((node, [int(x) for x in S], c, float(gain[j, b] - whole))); self._grow(Z, B, H, r - h[:, None] * (D @ c), h, mm, level - 1, out, node, soft)",
 "out.append((node, [int(x) for x in S], c, float(gain[j, b] - whole))); q_ = len(out); self._grow(Z, B, H, r, h, mm, level - 1, out, node, soft)\n            if len(out) > q_: out[q_ - 1] = (node, [int(x) for x in S], c * 0, out[q_ - 1][3])"))   # a child starts from zero, not from its parent
V={'full':lambda k,s:N(kind=k,seed=s),
 'no varying effects':lambda k,s:N(kind=k,seed=s,columns=0),
 'no conditions':lambda k,s:N(kind=k,seed=s,depth=(0,)),
 'hard borders only':lambda k,s:N(kind=k,seed=s,soft=0.0),
 'no residual steps':lambda k,s:N(kind=k,seed=s,rounds=1,rate=1.0,sample=1.1),
 'no inheritance':lambda k,s:NOINH(kind=k,seed=s),
 'no global start':lambda k,s:N(kind=k,seed=s,base=False),
 'columns at random':lambda k,s:RND(kind=k,seed=s)}
T=[("1028_SWD","number"),("197_cpu_act","number"),("225_puma8NH","number"),("503_wind","number"),("522_pm10","number"),("547_no2","number"),("666_rmftsa_ladata","number"),("537_houses","number"),("564_fried","number"),("218_house_8L","number"),
("churn","yes-no"),("credit_approval_germany","yes-no"),("phoneme","yes-no"),("saheart","yes-no"),("spambase","yes-no"),("titanic","yes-no"),("magic","yes-no"),("adult","yes-no"),
("contraceptive_method","classes"),("page_blocks","classes"),("vehicle","classes"),("yeast","classes"),("led7","classes"),("sleep","classes")]
def one(t):
    n,k=t; i=[0]
    def f(m):
        def g(Xa,ya,Xb,kind): 
            M=V[m](k,0).fit(Xa,ya); return M.predict(Xb)
        return g
    try: return n,k,run(n,k,{m:f(m) for m in V},folds=3,cap=1200)[0]
    except Exception as e: return n,k,repr(e)[:200]
if __name__=='__main__':
    R={}
    with Pool(2) as P:
        for n,k,r in P.imap_unordered(one,T):
            if isinstance(r,str): print(n,r,flush=True); continue
            R[n]=r; json.dump(R,open('parts.json','w')); print(n,{a:round(b,4) for a,b in r.items()},flush=True)
    for m in V: d=np.array([np.log(max(r[m],1e-3)/max(r['full'],1e-3)) for r in R.values()]); print(f"{m:22} error x{np.exp(d.mean()):.3f}  median x{np.exp(np.median(d)):.3f}  full better on {int((d>.002).sum())}, worse on {int((d<-.002).sum())} of {len(d)}")
