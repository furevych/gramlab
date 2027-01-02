import sys,os,gzip,io,time,json,numpy as np,warnings,urllib.request
warnings.filterwarnings('ignore'); sys.path.insert(0,'/tmp/audit')
from sklearn.model_selection import StratifiedKFold,KFold
from sklearn.metrics import log_loss,roc_auc_score,r2_score,accuracy_score
D='/tmp/bench/d'; os.makedirs(D,exist_ok=True)
def load(n):
    f=f'{D}/{n}.gz'
    if not os.path.exists(f): urllib.request.urlretrieve(f'https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{n}/{n}.tsv.gz',f)
    t=gzip.open(f,'rt').read().strip().split('\n'); h=t[0].split('\t'); A=np.array([[float(x) if x not in('','NA','nan') else np.nan for x in l.split('\t')] for l in t[1:]]); k=h.index('target'); return np.delete(A,k,1),A[:,k]
def score(kind,y,p,cl=None):
    if kind=='number': return 1-r2_score(y,p)
    return log_loss(y,np.clip(p,1e-6,1-1e-6) if p.ndim==1 else np.clip(p,1e-6,1)/np.clip(p,1e-6,1).sum(1,keepdims=True),labels=cl)
def run(n,kind,models,folds=3,cap=5000):
    X,y=load(n)
    if len(y)>cap: i=np.random.default_rng(0).choice(len(y),cap,replace=False); X,y=X[i],y[i]
    cl=None
    if kind!='number': cl=np.unique(y); y=np.searchsorted(cl,y); cl=np.arange(len(cl))
    S=(KFold(folds,shuffle=True,random_state=1) if kind=='number' else StratifiedKFold(folds,shuffle=True,random_state=1)).split(X,y); R={m:[] for m in models}; T={m:0 for m in models}
    for a,b in S:
        for m,f in models.items():
            t=time.time(); R[m].append(score(kind,y[b],f(X[a],y[a],X[b],kind),cl)); T[m]+=time.time()-t
    return {m:float(np.mean(v)) for m,v in R.items()},T
SETS={'number':['1028_SWD','1029_LEV','197_cpu_act','225_puma8NH','503_wind','522_pm10','529_pollen','547_no2','666_rmftsa_ladata'],
 'yes-no':['churn','credit_approval_australia','credit_approval_germany','hypothyroid','phoneme','profb','saheart','spambase','tic_tac_toe','titanic','tokyo1','monk2','ring'],
 'classes':['car_evaluation','contraceptive_method','led24','mfeat_morphological','page_blocks','segmentation','vehicle','vowel','waveform_21','yeast','satimage']}
