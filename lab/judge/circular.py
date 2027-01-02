s=open('lab/judge/first.py').read(); exec(s[:s.index('def one(')])
M={}; psy={}; why={}
for per,med,reason in c.execute('select person,medicine,reason_icd10 from medicines'):
    M[per]=M.get(per,0)+1; r=(reason or '').upper().strip()
    mind=r.startswith('F') or any(k in (med or '').lower() for k in('traline','oxetine','citalopram','faxine','bupropion','trazodone','mirtazapine','duloxetine','triptyline','zolam','zepam','zolpidem','quetiapine','aripiprazole','lithium','buspirone','lamotrigine','olanzapine','risperidone','hydroxyzine','vortioxetine','vilazodone','gabapentin'))
    pain=r.startswith(('M','R52','G','G47'))
    if mind: psy[per]=psy.get(per,0)+1
pid=[r[cols.index('person')] for r in D]; total=np.array([M.get(x,0) for x in pid],float); rest=np.array([M.get(x,0)-psy.get(x,0) for x in pid],float)
y=OUT['low mood 10+'][0]; ok=np.isfinite(y)&A; print('agree with the count column',np.corrcoef(total[ok],np.nan_to_num(V['medicines'][ok]))[0,1],'people with a mind medicine',float(np.mean([x in psy for x in np.array(pid)[ok]])))
hard=[k for k in base if who.get(k,'record') in('instrument','laboratory','record')]; H=np.column_stack([V[k] for k in hard]); ill=np.column_stack([V[k] for k in('diabetes','told_hypertension','asthma','heart_failure','coronary_disease','stroke','cancer')]); other=np.column_stack([V[k] for k in('income','education','smokes_now','sleep_hours')])
def gap(v,B): q=np.full(len(v),np.nan); q[ok]=v[ok]-w.explained(B[ok],v[ok])[1]; return q
for name,v,B in(('all medicines, body',total,H),('without medicines for the mind, body',rest,H),('without them, body and told illnesses',rest,np.column_stack([H,ill]))):
    g=gap(v,B)[ok]; yy=y[ok]; q=np.quantile(g,[.25,.5,.75]); k=np.digitize(g,q); print(f'{name:40} AUC {roc_auc_score(yy,g):.3f}  low mood by quarter:',[f'{yy[k==z].mean():.1%}' for z in range(4)])
    w8=V['weight_exam'][ok]; print(' '*40,'for the US population:',[f'{np.average(yy[k==z],weights=w8[k==z]):.1%}' for z in range(4)])
