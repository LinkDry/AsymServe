"""Render publication-size vector charts from archived R3.6/R4 data and the R5 paired audit."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parents[2]
out=root/'.local/paper/figures'
out.mkdir(parents=True,exist_ok=True)
def read(s):
    return pd.read_csv(root/'reports'/s)
def r4(s):return read('04/derived/'+s+'.csv')
font='Times New Roman' if any(t.name=='Times New Roman' for t in font_manager.fontManager.ttflist) else 'DejaVu Serif'
mpl.rcParams.update({'font.family':font,'font.size':8,'font.weight':'bold','axes.labelweight':'bold',
 'axes.titleweight':'bold','axes.titlesize':8.5,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#627182','axes.linewidth':.55,'axes.axisbelow':True,'axes.grid':True,
 'grid.linewidth':.42,'grid.color':'#dee3e8','axes.grid.axis':'y','xtick.major.size':2.1,
 'ytick.major.size':2.1,'xtick.major.pad':2,'ytick.major.pad':2,'legend.frameon':False,
 'legend.fontsize':7.6,'legend.handlelength':1.65,'legend.handletextpad':.35,
 'legend.columnspacing':1.1,'lines.linewidth':1.26,'lines.markersize':3.6,'pdf.fonttype':42,
 'text.color':'#192836','axes.labelcolor':'#192836','xtick.color':'#192836','ytick.color':'#192836'})
blue,red,teal,gold,purple,grey='#135694','#c24d26','#00826e','#ac7409','#82539b','#525967'
def save(f,key):
    f.canvas.draw()
    f.savefig(out/(key+'.pdf'),bbox_inches='tight',pad_inches=.025,metadata={'CreationDate':None,'Creator':'Matplotlib'})
    plt.close(f)
def top(f,a,n):
    h,l=a.get_legend_handles_labels()
    f.legend(h,l,ncol=n,loc='lower center',bbox_to_anchor=(.5,.987),borderaxespad=0)

# One population, two different estimands.
cal=read('03_6/calibration.csv.gz')
d=cal[cal.ds=='D19'].groupby('model')[['k1','k2','k3','k4']].mean()
w=cal.groupby(['ds','model']).window.mean().unstack()
f,(a,b)=plt.subplots(1,2,figsize=(3.46,1.39),gridspec_kw={'wspace':.52})
for m,c,mk in zip(['little','small','base'],[gold,teal,blue],['s','^','o']):
    a.plot(range(1,5),d.loc[m],color=c,marker=mk,label=m.title())
a.set(xticks=range(1,5),ylabel='Frame NMSE',xlabel='(a)  D19 frame',ylim=(0,.4))
v=(w.little-w.base).loc[['D19','D17','D18','RM_070703','Argos_56','Argos_43']]
b.barh(np.arange(6),v,color=['#a8cdea']*4+['#f7c4a9']*2,edgecolor=[blue]*4+[red]*2,height=.66)
b.axvline(0,color=grey,lw=.6)
b.set(yticks=range(6),yticklabels=['D19','D17','D18','RM','A56','A43'],xticks=[0,.05,.1,.15],xlabel='(b)  Little minus Base')
b.invert_yaxis()
top(f,a,3)
save(f,'calibration')

lut=read('03_6/selector.csv').query('batch<=16')
f,(a,b)=plt.subplots(1,2,figsize=(3.47,1.41),gridspec_kw={'wspace':.49})
plans=['dual','pad','bucket','serial']
cols=[red,purple,blue,grey]
for p,c,l,m in zip(plans,cols,['Dual','Padded','Bucket','Serial'],['s','^','o','d']):
    z=lut.query("size=='little' and combo=='AC' and plan==@p")
    a.plot(z.batch,z.cal/1000,color=c,label=l,marker=m,ls='--' if p=='serial' else '-')
a.set(xticks=[2,4,8,12,16],ylabel='Time (ms)',xlabel='(a)  Batch size',yticks=[.4,.8,1.2,1.6])
u=lut[lut.selected & (lut.combo.str.len()>1)].groupby(['batch','plan']).size().unstack(fill_value=0)
assert u.sum().sum()==174
base=0
for p,c in zip(plans,cols):
    if p not in u:continue
    b.bar(range(len(u)),u[p],bottom=base,color=c,alpha=.91,width=.77)
    base=base+u[p]
b.set(xticks=range(len(u)),xticklabels=u.index,ylabel='Winning plans',xlabel='(b)  Batch size',yticks=[0,10,20,30,40])
top(f,a,4)
save(f,'plans')

m=r4('matrix')
policies=['pool','guard','edfLittle','noDual','noShed']
styles=[(purple,'d',':','Pool'),(gold,'^','--','Guard'),(teal,'s','-.','EDF-L'),(red,'v','--','Dual'),(blue,'o','-','AsymServe')]
f,ax=plt.subplots(2,4,figsize=(7.08,2.95),sharex='col',gridspec_kw={'wspace':.28,'hspace':.18})
for j,(g,t) in enumerate(zip(['B1','B2','P2U','P2M'],['(a) Async, mixed','(b) 1 ms, mixed','(c) 2 ms, uniform','(d) 2 ms, mixed'])):
    a,b=ax[:,j]
    a.set_title(t)
    if j==0:
        a.set_ylabel('Effective NMSE')
        b.set_ylabel('Valid rate (k/s)')
    for p,(c,s,ls,l) in zip(policies,styles):
        z=m[(m.group==g)&(m.policy==p)].sort_values('rate')
        for panel,y in [(a,z.eff),(b,z.valid_rps/1000)]:
            panel.plot(z.rate/1000,y,color=c,marker=s,ls=ls,label=l,ms=3.8,
                       mfc=c if p=='noShed' else 'white',mew=.85,lw=1.35 if p=='noShed' else 1)
    b.set_xticks(z.rate/1000,[f'{x:g}' for x in z.rate/1000])
    a.set_ylim(bottom=0)
    b.set_ylim(bottom=0)
    b.set_xlabel('Offered load (k/s)')
top(f,ax[0,0],5)
save(f,'loads')

# Per-seed matched differences, positive favors default.
u=read('05/paired.csv')
f,a=plt.subplots(figsize=(3.45,1.66))
conditions=[('B1',1200,'edfLittle'),('B1',2000,'edfLittle'),('P2U',5000,'noDual'),('P2U',5000,'noPad'),('P2U',5000,'noShape'),('P2U',6000,'guard')]
for i,(g,r,p) in enumerate(conditions):
    z=u[(u.group==g)&(u.rate==r)&(u.other==p)]
    assert len(z)==3
    for off,y,c,mk,label in [(-.13,z.gain_only_default+z.gain_only_other,blue,'o','Validity changed'),(.13,z.gain_both,red,'s','Both valid')]:
        assert y.min()>-.012 and y.max()<.22
        a.vlines(i+off,y.min(),y.max(),color=c,lw=1.1)
        a.scatter([i+off]*3,y,s=10,marker=mk,edgecolor=c,facecolor='white',lw=.7,label=label if i==0 else None)
        a.scatter(i+off,y.mean(),s=9,color=c,marker=mk)
a.axhline(0,color=grey,lw=.65)
a.axvline(1.5,color=grey,lw=.6,ls=':')
a.set(xticks=range(6),xticklabels=['EDF-L\n1.2','EDF-L\n2','Dual\n5','Padded\n5','Single\n5','Guard\n6'],ylabel='Difference in loss',ylim=(-.012,.22),yticks=[0,.05,.10,.15,.20])
a.text(.5,.177,'Async',ha='center')
a.text(2.68,.177,'2 ms, uniform',ha='center')
top(f,a,2)
save(f,'pairs')

z=r4('trace_series').query("group=='T0' and seed==10611").sort_values('end_ms')
d=z[z.policy=='noShed']
x=d.end_ms.to_numpy()/1000
f,ax=plt.subplots(4,1,figsize=(3.51,3.38),sharex=True,gridspec_kw={'hspace':.20})
ax[0].fill_between(x,0,d.rps/1000,color='#bfd6ec')
ax[0].plot(x,d.rps/1000,color=blue,lw=.9)
ax[0].set(ylabel='Load (k/s)',ylim=(0,6),yticks=[0,3,6])
ax[1].stackplot(x,d.little*100,d.small*100,d.base*100,colors=['#c8daed','#77bcad','#e89c6a'])
ax[1].plot(x,d.bucket*100,color='#22303b',lw=.9,ls='--')
ax[1].set(ylabel='Share (%)',yticks=[0,50,100],ylim=(0,100))
for j,(p,c,ls,name) in enumerate([('noDual',purple,':','Dual'),('noShed',blue,'-','AsymServe'),('sloOnly',red,'--','SLO')]):
    q=z[z.policy==p]
    np.testing.assert_allclose(q.end_ms/1000,x)
    for a,y in zip(ax[2:],[q.p99,q.eff]):a.plot(x,y,color=c,ls=ls,lw=.92,label=name)
ax[2].set(ylabel='P99 (ms)',ylim=(0,None))
ax[3].set(ylabel='Eff. NMSE',xlabel='Window end (s)',xticks=range(0,11,2),xlim=(0,10),ylim=(0,None))
top(f,ax[2],3)
save(f,'trace')

v=r4('contend')
f,ax=plt.subplots(1,2,figsize=(3.45,1.46),gridspec_kw={'wspace':.43})
for p,c,mk,ls,l in [('noDual',red,'v','--','Dual'),('edfLittle',teal,'s','-.','EDF-L'),('noShed',blue,'o','-','AsymServe')]:
    for a,g,lab in zip(ax,['B2','P2M'],['(a)  1 ms, 3k/s','(b)  2 ms, 4k/s']):
        d=v[(v.group==g)&(v.policy==p)].sort_values('rep')
        assert len(d)==3
        a.plot([0,20,40],d.eff,label=l,color=c,marker=mk,mfc=c if p=='noShed' else 'white',ls=ls)
        a.set(xticks=[0,20,40],xlabel=lab,ylim=(0,.9),yticks=[0,.2,.4,.6,.8])
ax[0].set_ylabel('Effective NMSE')
top(f,ax[0],3)
save(f,'contention')
