"""Post-hoc matched outcomes from R4. No fitting, random numbers or new service runs."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'reports'
src = root / '04' / 'matrix'
dest = root / '05'
dest.mkdir(exist_ok=True)
order = pd.read_csv(src/'order.csv').set_index('job')
runs = pd.read_csv(src.parent/'derived/matrix_runs.csv').set_index('job')
a = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(src.glob('requests*.csv.gz'))],ignore_index=True)
assert len(a)==645000 and not a.duplicated(['job','id']).any()
a=a[a.id>=100].copy()
elapsed=a.end-a.arrival
a['late']=(a.bid<0)|(elapsed>a.slo)
dt=a.ds.map({0:np.inf,1:500,2:500,3:500,4:1000,5:np.inf})
a['frame']=np.ceil(elapsed/dt).astype(int)
assert (a.frame[dt<np.inf]>0).all()
a['stale']=(a.frame>4)&~a.late
a['valid']=~(a.stale|a.late)
a['loss']=np.where(a.valid,a[['window','k1','k2','k3','k4']].values[np.arange(len(a)),a.frame.clip(0,4)],1.)
a['residual']=a.valid*a.loss
a['over1']=a.valid & (a.loss>1)
metrics=['late','stale','valid','loss','residual','over1']
g=a.groupby('job')[metrics].mean()
for col,key in [('loss','eff'),('late','miss'),('valid','valid_n')]:
    np.testing.assert_allclose(g[col],runs.loc[g.index,key]/(900 if col=='valid' else 1),atol=1e-8)
np.testing.assert_allclose(g.loss,g.late+g.stale+g.residual)
out=order.join(g).groupby(['group','rate','policy'])[metrics].mean()
out.to_csv(dest/'outcomes.csv',float_format='%.9g')
rows=[]
for (group,rate,policy),v in out.iterrows():
    if policy=='noShed':
        continue
    x=out.loc[(group,rate,'noShed')]
    dv=x.valid-v.valid
    de=v.residual-x.residual
    assert abs(de+dv-(v.loss-x.loss))<1e-9
    rows.append([group,rate,policy,dv,de,-de/dv if abs(dv)>1e-12 else np.nan,
                 de+dv*.5,de+dv,de+dv*2])
pd.DataFrame(rows,columns='group rate other valid_difference error_difference tie_weight gain_half gain_one gain_two'.split()).to_csv(
    dest/'penalty.csv',index=False,float_format='%.10g')
pairs=[]
for (group,rate,seed),jobs in order.groupby(['group','rate','seed']):
    by={r.policy:a[a.job==j].sort_values('id').reset_index(drop=True) for j,r in jobs.iterrows()}
    x=by['noShed']
    for policy,y in by.items():
        if policy=='noShed': continue
        cols=['id','ds','sample','slo','arrival']
        assert x[cols].equals(y[cols])
        masks=[x.valid&~y.valid,~x.valid&y.valid,x.valid&y.valid,~x.valid&~y.valid]
        delta=y.loss-x.loss
        gains=[delta.where(mask,0).mean() for mask in masks]
        assert abs(sum(gains)-delta.mean())<1e-10 and gains[-1]==0
        pairs.append([group,rate,seed,policy,*[m.sum() for m in masks],*gains[:3],delta.mean()])
p=pd.DataFrame(pairs,columns='group rate seed other only_default only_other both neither gain_only_default gain_only_other gain_both gain_total'.split())
p.to_csv(dest/'paired.csv',index=False,float_format='%.10g')
print(out.loc[('P2U',6000)].loc[['guard','noShed']])
print(out.loc[('P2U',5000)].loc[['noDual','noShed','noPad','noShape']])
for group,rate,others in [('B1',1200,['edfLittle']),('P2U',5000,['noDual','noPad','noShape']),('P2U',6000,['guard'])]:
    print(p[(p.group==group)&(p.rate==rate)&p.other.isin(others)].groupby('other').mean(numeric_only=True).round(6).to_string())
print('PASS',len(g),'runs,',len(a),'scored,',len(p),'matched comparisons')
