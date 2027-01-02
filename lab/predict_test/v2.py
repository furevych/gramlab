import sys; sys.path.insert(0,'/tmp/bench')
from bench import *; from gramlab.system import tabular as t; import time,json
t.partners()
def table(n,k,cap):
    X,y=load(n)
    if len(y)>cap: i=np.random.default_rng(0).choice(len(y),cap,replace=False); X,y=X[i],y[i]
    if k!='number': cl,c=np.unique(y,return_counts=True); ok=np.isin(y,cl[c>=8]); X,y=X[ok],y[ok]
    T={f'c{j}':['' if np.isnan(v) else repr(float(v)) for v in X[:,j]] for j in range(X.shape[1])}; T['y']=[repr(float(v)) for v in y]; return T
def go(n,k,cap=2000,which=('new+c',)):
    T=table(n,k,cap); o={}
    for w in which:
        s=time.time(); r,_,_=t.learn(T,'y',kind=k,folds=3,minutes=30,methods=t.OWN if w.startswith('old') else None,extra=w.endswith('+c')); tag='' if w=='new+c' else ' ['+w+']'
        for x in r['methods'][1:]: o[x['method']+f' [{w}]']=1-x['better_than_nothing']
        o[f'sec [{w}]']=time.time()-s
        if w.endswith('+c'): o['names']=[c for c in r.get('left_out',[])]
    return o
if __name__=='__main__':
    W=json.loads(sys.argv[1]); R={}; cap=int(sys.argv[3]) if len(sys.argv)>3 else 2000
    for n,k in W:
        try: R[n]=(k,go(n,k,cap))
        except Exception as e: print(n,'ERROR',repr(e)[:200]); continue
        o=R[n][1]; print(f'{n[:22]:22}',' '.join(f"{w}:{o[f'Mix of all [{w}]']:.4f}({o[f'sec [{w}]']:.0f}s)" for w in ('new+c',)),f"lgb:{o['LightGBM [new+c]']:.4f} cat:{o['CatBoost [new+c]']:.4f}",flush=True); json.dump(R,open(sys.argv[2],'w'))
