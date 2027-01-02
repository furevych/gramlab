# few people, many columns, learned on one survey round and tried on the other: does judging help?
import sys,sqlite3,numpy as np,warnings,json; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
from gramlab.system import weigh as w; import lightgbm as L; from sklearn.metrics import roc_auc_score; from sklearn.linear_model import LogisticRegression; from joblib import Parallel,delayed
c=sqlite3.connect('gramlab-data/datasets/health-survey/health-survey.sqlite'); cols=[x[1] for x in c.execute('pragma table_info(people)')]; D=c.execute('select * from people').fetchall(); who=dict(c.execute('select name,told_by from columns'))
V={k:np.array([np.nan if r[i] is None or r[i]=='' else float(r[i]) for r in D]) for i,k in enumerate(cols) if k not in('person','round')}; rnd=np.array([str(r[1]) for r in D]); A=rnd=='2017-2020'
no={'weight_exam','weight_blood','stratum','cluster','vitamin_d'}; base=[k for k in V if k not in no]
mx=np.fmax(np.fmax(V['heart_failure'],V['coronary_disease']),V['stroke'])
OUT={'heart or stroke':(mx,{'heart_failure','coronary_disease','stroke'}),'high sugar':(np.where(np.isfinite(V['hba1c']),V['hba1c']>=6.5,np.nan),{'hba1c','diabetes'}),'pressure 140+':(np.where(np.isfinite(V['systolic']),V['systolic']>=140,np.nan),{'systolic','diastolic','told_hypertension','bp_medicine'}),'poor kidneys':(np.where(np.isfinite(V['creatinine']),V['creatinine']>=1.3,np.nan),{'creatinine'}),'low mood 10+':(np.where(np.isfinite(V['depression_score']),V['depression_score']>=10,np.nan),{'depression_score'})}
def trees(a,y,b,wt=None):
    r=0
    for s in range(3):
        q=dict(n_estimators=100,learning_rate=.04,num_leaves=6,min_child_samples=15,colsample_bytree=.6,subsample=.8,subsample_freq=1,reg_lambda=5,random_state=s,verbose=-1,n_jobs=1)
        if wt is not None: q['feature_contri']=[max(1e-3,float(z)) for z in wt]
        r=r+L.LGBMClassifier(**q).fit(a,y).predict_proba(b)[:,1]
    return r
def line(a,y,b,wt=None):
    m=np.nanmedian(a,0); m=np.nan_to_num(m); a=np.where(np.isfinite(a),a,m); b=np.where(np.isfinite(b),b,m); u,s=a.mean(0),a.std(0)+1e-9; wt=np.ones(a.shape[1]) if wt is None else wt
    return LogisticRegression(C=.02,max_iter=500).fit((a-u)/s*wt,y).predict_proba(np.clip((b-u)/s,-4,4)*wt)[:,1]
def one(o,n,s):
    y,bad=OUT[o]; N=[k for k in base if k not in bad]; X=np.column_stack([V[k] for k in N]); ok=np.isfinite(y); r=np.random.default_rng(s); i=r.choice(np.flatnonzero(ok&A),n,replace=False); t=np.flatnonzero(ok&~A); told={k:who.get(k,'record') for k in N}
    F=r.normal(size=(len(y),60)); F[:,30:]=(F[:,30:]>1.3); X=np.column_stack([X,F]); N=N+[f'nothing {k}' for k in range(60)]; told.update({f'nothing {k}':'record' for k in range(60)})       # 60 columns that say nothing, like most masked counts
    ag=np.digitize(V['age'],[45,65]); J=w.judge(X[i],N,y[i],told,groups={'age group':ag[i],'sex':V['female'][i]},other=X[t],repeats=3); wt=np.array([j['weight'] for j in J]); imp=np.array([j['important'] for j in J]); use=wt>0; prior=np.array([w.START.get(told[k],.7) for k in N]); obj=np.array([j['objective'] for j in J]); R={}
    a,b,ya,yb=X[i],X[t],y[i],y[t]; z=lambda p:(p-p.mean())/p.std(); im=np.maximum(imp,.05)
    T,Lq,Lw=trees(a,ya,b),line(a,ya,b),line(a,ya,b,im)
    k=len(N)-60; both=np.vstack([X[i],X[t]])                       # unusual indicators: expectations learned on the learning people only
    G=[];M=[]; hard=[j for j in range(k) if told[N[j]] in('instrument','laboratory','record')]
    for j in range(k):
        if told[N[j]] in('patient','doctor') and len(np.unique(X[i,j][np.isfinite(X[i,j])]))>4:
            g=np.isfinite(a[:,j]); share,e=w.explained(a[:,hard],a[:,j],s); m=w._boost('number',s).fit(a[g][:,hard],a[g,j]); G.append(a[:,j]-e); M.append(b[:,j]-m.predict(b[:,hard]))
    ga,gb=np.column_stack([a]+G),np.column_stack([b]+M); im2=np.r_[im,np.full(len(G),.5)]
    R={'equal':z(T)+z(Lq),'trees alone':T,'simple alone':Lq,'simple weighted alone':Lw,'trees + weighted simple':z(T)+z(Lw),'trees + 2x weighted simple':z(T)+2*z(Lw),'trees with gaps':trees(ga,ya,gb),'trees + weighted simple, with gaps':z(trees(ga,ya,gb))+z(line(ga,ya,gb,im2)),'with gaps in the simple one only':z(T)+z(line(ga,ya,gb,im2))}
    R={'x | '+q:roc_auc_score(yb,v) for q,v in R.items()}
    f=np.array(['nothing' in k for k in N]); return o,n,s,R,float((~use[f]).mean()),float((~use[~f]).mean())
Z=Parallel(2)(delayed(one)(o,n,s) for o in OUT for n in (400,1150) for s in range(20,28))
json.dump(Z,open('lab/judge/small2.json','w'))
for n in (400,1150):
    z=[x for x in Z if x[1]==n]; print('\npeople',n,'| empty columns left out',round(np.mean([x[4] for x in z]),2),'real ones left out',round(np.mean([x[5] for x in z]),2))
    for k in z[0][3]:
        e=k.split(' | ')[0]+' | equal'; d=np.array([x[3][k]-x[3][e] for x in z]); by=[np.mean([x[3][k]-x[3][e] for x in z if x[0]==o]) for o in OUT]; print(f"  {k:38} AUC {np.mean([x[3][k] for x in z]):.4f}  {d.mean():+.4f} better {int((d>0).sum())} of {len(d)}   by outcome",' '.join(f'{x:+.3f}' for x in by))
