src=open('/tmp/choose/fast.py').read().split("import itertools")[0].split("def choose")[0]; exec(src)
import sys,pickle; sys.path.insert(0,'/tmp/audit'); from gramlab.system.dialogue import content,missing_words
S=pickle.load(open('/tmp/choose/new_scores.pkl','rb'))+pickle.load(open('/tmp/choose/new_scores_b.pkl','rb')); assert len(S)==len(rows); print(len(rows))
L={'s':50,'a':8,'d':50,'e':8}; MON='january february march april may june july august september october november december'.split()
def words(p): return f"{p['title']}. {p['text']}"[p['read'][1]:p['read'][2]]
def key(x): return re.sub(r'\s+',' ',norm(x)).strip()
def fit(q,a):
    w=q.lower().split(); w=next((x for x in w if x in('who','whose','when','where','which','what','how')),''); m='how many' in q.lower() or 'how much' in q.lower()
    if w=='when': return float(bool(re.search(r'\d',a)) or any(x in a.lower() for x in MON))
    if m: return float(bool(re.search(r'\d|one|two|three|four|five|six|seven|eight|nine|ten',a.lower())))
    if w in('who','whose','where'): return float(bool(re.search(r'[A-Z]',a)) and not re.fullmatch(r'[\d\W]+',a))
    return .5
X,Y,G=[],[],[]
for i,r in enumerate(rows):
    P=r['pool']; J=[j for j,p in enumerate(P) if p['rank']<L[p['src']]]; J=sorted(J,key=lambda j:-S[i][j]); J=[j for j in J if 'read' in P[j]][:10]; q=r['question']; qw=set(key(q).split()); c=max(1,len(content(q)))
    A=[key(words(P[j])) for j in J]; t=np.array([P[j]['read'][0]+1.5*S[i][j] for j in J]) if J else np.zeros(0); pr=np.exp((t-t.max())/4) if len(t) else t
    for n,j in enumerate(J[:10]):
        a=A[n]; same=[m for m in range(len(J)) if m!=n and a and A[m] and (a==A[m] or (len(a)>3 and (f' {a} ' in f' {A[m]} ' or f' {A[m]} ' in f' {a} ')))]; other=[m for m in same if P[J[m]]['title']!=P[j]['title']]; men=[m for m in range(len(J)) if m!=n and a and len(a)>3 and f' {a} ' in norm(P[J[m]]['text'])]
        X.append([t[n],P[j]['read'][0],S[i][j],sum(pr[m] for m in same),sum(pr[m] for m in other),len({P[J[m]]['title'] for m in men}),fit(q,words(P[j])),len(missing_words(q,f"{P[j]['title']} {P[j]['text']}"))/c,np.mean([w in qw for w in a.split()]) if a else 1.,min(12,len(a.split())),float(P[j]['src'] in 'de'),float(P[j]['src'] in 'ae'),n,len(missing_words(q,P[j]['title']))/c]); Y.append(ok(P[j],r)); G.append(i)
N=['total','reader','picker','agree','agree other article','mentioned in articles','kind fits','question words missing','answer words in question','length','from library','from whole article','place','title misses']
X,Y,G=np.array(X,float),np.array(Y,float),np.array(G); pickle.dump((X,Y,G,N),open('agree10.pkl','wb')); M=X.mean(0),X.std(0)+1e-9; Z=(X-M[0])/M[1]
ids=[np.flatnonzero(G==i) for i in range(len(rows))]
def logit(tr,cols,lam):
    from scipy.optimize import minimize
    use=[ids[i] for i in tr if len(ids[i]) and Y[ids[i]].any()]; A=[Z[u][:,cols] for u in use]; B=[Y[u] for u in use]
    def f(w):
        v=0;g=np.zeros(len(w))
        for a,b in zip(A,B): s=a@w; e=np.exp(s-s.max()); p=e/e.sum(); h=p*b; hs=h.sum()+1e-12; v-=np.log(hs); g-=a.T@(h/hs-p)
        return v/len(A)+lam*(w@w),g/len(A)+2*lam*w
    return minimize(f,np.zeros(len(cols)),jac=True,method='L-BFGS-B').x
def pick(score): return np.array([bool(len(u)) and bool(Y[u][np.argmax(score[u])]) for u in ids],float)
fixed=pick(X[:,0]); print('fixed rule',fixed.mean(),'best possible',np.mean([bool(len(u)) and Y[u].any() for u in ids]))
sets={'reader+picker':[1,2],'+agreement':[1,2,3,4,5],'+kind, missing, echo':[1,2,6,7,8,9],'all':list(range(1,14)),'agreement + sources':[1,2,3,4,5,10,11,13]}; rng=np.random.default_rng(0)
import lightgbm as lgb
res={k:[] for k in list(sets)+['trees on all']}; keep={}
for rep in range(5):
    f=rng.permutation(len(rows))%5
    for k,c in sets.items():
        s=np.zeros(len(X))
        for v in range(5): w=logit(np.flatnonzero(f!=v),c,.02); u=f[G]==v; s[u]=Z[u][:,c]@w
        x=pick(s); res[k].append(x.mean()); keep.setdefault(k,[]).append(x)
    s=np.zeros(len(X))
    for v in range(5): u=f[G]==v; m=lgb.LGBMClassifier(n_estimators=120,num_leaves=7,learning_rate=.04,min_child_samples=40,colsample_bytree=.7,subsample=.8,subsample_freq=1,verbose=-1).fit(X[~u],Y[~u]); s[u]=m.predict_proba(X[u])[:,1]
    x=pick(s); res['trees on all'].append(x.mean()); keep.setdefault('trees on all',[]).append(x)
for k,v in res.items():
    d=np.mean(keep[k],0)-fixed; b=d[np.random.default_rng(1).integers(0,len(d),(2000,len(d)))].mean(1); print(f"{k:24} {np.mean(v):.2%}  against fixed {d.mean():+.2%} ({np.percentile(b,2.5):+.2%} to {np.percentile(b,97.5):+.2%}) won {(d>.5).sum()} lost {(d<-.5).sum()}")
w=logit(range(len(rows)),sets['all'],.02); print({N[c]:round(x,2) for c,x in zip(sets['all'],w)})
