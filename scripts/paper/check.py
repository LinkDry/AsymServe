"""Verify independent chart/table support and the mixed-path microbenchmark."""
from pathlib import Path
import numpy as np
import pandas as pd

reports = Path(__file__).resolve().parents[2] / 'reports'
root = reports / '05'
data = reports / '04' / 'derived'
runs = pd.read_csv(data/'matrix_runs.csv')
paired = pd.read_csv(root/'paired.csv')
assert len(runs)==645 and runs.n.sum()==580500 and len(paired)==594
assert runs.seed.nunique()==3 and not runs.duplicated(['group','rate','policy','seed']).any()
wide = runs.pivot(index=['group','rate','seed'],columns='policy',values='eff')
for (g,r,s,p), row in paired.set_index(['group','rate','seed','other']).iterrows():
    z=wide.loc[(g,r,s)]
    assert abs(z[p]-z.noShed-row.gain_total)<1e-8
    assert row.only_default+row.only_other+row.both+row.neither==900
    assert abs(row.gain_only_default+row.gain_only_other+row.gain_both-row.gain_total)<1e-8
for g,r,policy,counts in [('B1',1200,'edfLittle',[0,3,2697,0]),('P2U',5000,'noDual',[311,63,2088,238])]:
    z=paired[(paired.group==g)&(paired.rate==r)&(paired.other==policy)]
    assert (z.gain_total>0).all()
    assert z[['only_default','only_other','both','neither']].sum().tolist()==counts

means=pd.read_csv(data/'matrix.csv').set_index(['group','rate','policy'])
out=pd.read_csv(root/'outcomes.csv').set_index(['group','rate','policy'])
assert means.index.equals(out.index)
for x,y in [('eff','loss'),('miss','late')]:
    np.testing.assert_allclose(means[x],out[y],atol=1e-8)
np.testing.assert_allclose(means.valid_n/900,out.valid,atol=1e-8)
np.testing.assert_allclose(out.loss,out.residual+out.stale+out.late,atol=1e-8)
for group,r,p,red in [('B1',1200,'edfLittle',14.35),('B1',2000,'edfLittle',4.46),
                     ('P2U',5000,'noDual',23.8),('P2U',5000,'noPad',16.6),('P2U',5000,'noShape',32.3)]:
    s=means.loc[(group,r)]
    assert round(100*(1-s.loc['noShed','eff']/s.loc[p,'eff']),2 if group=='B1' else 1)==red
for p in ['noShed','noDual','noPad','noShape']:
    assert means.loc[('P2U',5000,p),'little']==1
pen=pd.read_csv(root/'penalty.csv').set_index(['group','rate','other'])
for p in ['guard','noDual']:
    r=6000 if p=='guard' else 5000
    item=pen.loc[('P2U',r,p)]
    assert item.gain_half>0
    assert np.isclose(item.tie_weight*item.valid_difference+item.error_difference,0)
    print('P2U',r,p,'tie penalty',round(item.tie_weight,5))
print('PASS R4 matrix, matched outcomes, penalty crossovers')
# Independent capture medians from all 40 profile samples per plan.
s=reports/'03_6'
f=pd.read_csv(s/'fresh.csv')
k=['size','combo','batch','counts']
f=f[(f.batch<=16)&(f.combo.str.len()>1)]
assert f.groupby(k+['plan']).size().eq(40).all()
tab=f.pivot_table(index=k,columns='plan',values='us',aggfunc='median')
tab['oracle']=tab.min(axis=1)
chosen=pd.read_csv(s/'selector.csv')
t=chosen[chosen.selected].set_index(k)
tab['selected']=[row[t.loc[i,'plan']] for i,row in tab.iterrows()]
assert len(tab)==174 and tab.selected.eq(tab.oracle).sum()==173
tab.to_csv(root/'path_check.csv',float_format='%.10g')
print('PASS 173/174 fastest. Equal-weight means of template medians in us')
print(tab.mean().round(4).to_string())
