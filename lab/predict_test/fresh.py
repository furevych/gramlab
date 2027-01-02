import sys; sys.path.insert(0,'/tmp/bench')
from v2 import *
import lightgbm as L
def tuned(X,y,kind,seed,secs):
    """a rival: 15 random settings of LightGBM, the best on rows kept aside, then trained on all rows"""
    g=np.random.default_rng(seed); a,b,c,d=t._inner(X,y,kind,seed); M=L.LGBMRegressor if kind=='number' else L.LGBMClassifier; best=(np.inf,)
    for i in range(15):
        q=dict(learning_rate=.05,num_leaves=int(g.choice([4,7,15,31,63,127])),min_child_samples=int(g.choice([3,8,20,50])),subsample=float(g.choice([.6,.8,1.])),subsample_freq=1,colsample_bytree=float(g.choice([.4,.6,.8,1.])),reg_lambda=float(g.choice([0,1,5,20])),random_state=seed,n_jobs=-1,verbose=-1)
        m=M(n_estimators=2000,**q).fit(a,c,eval_set=[(b,d)],callbacks=[L.early_stopping(50,verbose=False)]); s=list(m.best_score_['valid_0'].values())[0]
        if s<best[0]: best=(s,q,max(10,int((m.best_iteration_ or 50)*1.1)))
    return M(n_estimators=best[2],**best[1]).fit(X,y)
if __name__=='__main__':
    cap=int(sys.argv[1]); out=sys.argv[2]; W=json.load(open('fresh.json')); W=W if len(sys.argv)<4 else [w for w in W if w[0] in sys.argv[3].split(',')]; R={}
    for n,k in W:
        try:
            T=table(n,k,cap); o={}; s=time.time(); r,_,_=t.learn(T,'y',kind=k,folds=3,minutes=30); o['secs']=time.time()-s
            for x in r['methods'][1:]: o[x['method']]=1-x['better_than_nothing']
            o['New mix']=o.pop('Mix of all'); r,_,_=t.learn(T,'y',kind=k,folds=3,minutes=30,methods=t.OWN,extra=False); o['Old mix']=1-r['methods'][-1]['better_than_nothing']
            t.METHODS['tuned']=('LightGBM tuned',tuned); r,_,_=t.learn(T,'y',kind=k,folds=3,minutes=30,methods=['tuned'],extra=False); del t.METHODS['tuned']; o['LightGBM tuned']=1-r['methods'][1]['better_than_nothing']
        except Exception as e: t.METHODS.pop('tuned',None); print(n,'ERROR',repr(e)[:200],flush=True); continue
        R[n]=(k,o); json.dump(R,open(out,'w')); print(f"{n[:24]:24}{k:8} new {o['New mix']:.4f} old {o['Old mix']:.4f} tuned lgb {o['LightGBM tuned']:.4f} cat {o['CatBoost']:.4f} nodes {o['Nodes (own method)']:.4f} {o['secs']:.0f}s",flush=True)
    print('END')
