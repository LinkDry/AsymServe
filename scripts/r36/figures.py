"""Figures from per-run, per-seed, and aggregate observations. No fitted curves."""
from analyze import D,pd,np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
R=D/"test"
COL={"v3":"#b5243a","gate":"#6142a5","edfLittle":"#008676","little":"#728298",
     "guard":"#17385a","pool":"#c48217","whole":"#4f8cb3","continuous":"#947643",
     "gateDual":"#9170c4","dual":"#2982b6","pad":"#987745","shape":"#69813a"}
N={"v3":"v3","gate":"v3-gate","edfLittle":"EDF Little","guard":"Guard","little":"FIFO Little","pool":"Pool","whole":"Whole",
   "dual":"Dual","pad":"Pad","shape":"Same shape","gateDual":"Gate + dual","continuous":"Continuous"}
plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#bbc5cc",
    "axes.titlecolor":"#163452","axes.titleweight":"bold","axes.titlepad":9,"axes.labelcolor":"#163452",
    "text.color":"#163452","xtick.color":"#163452","ytick.color":"#163452"})
def savefig(f,name):
    for a in f.axes:
        a.set_axisbelow(True)
        a.grid(axis="y",color="#bac8d2",alpha=.32)
    f.savefig(D/(name+".png"),bbox_inches="tight",dpi=145)
    plt.close(f)
def fp16():
    f,a=plt.subplots(1,3,figsize=(11.8,3.2),layout="constrained")
    t=pd.read_csv(D/"precision_model.csv")
    for j,(name,col) in enumerate([("bf16","#8a9bb1"),("fp16","#008676")]):
        y=t[t.dtype==name].set_index("model").loc[["little","small","base"]]
        a[0].bar(np.arange(3)+.36*j,y.p99*1000,.35,color=col,label=name.upper())
    a[0].set_xticks(np.arange(3)+.18,["Little","Small","Base"])
    a[0].set(title="P99 absolute NMSE change",ylabel="Window NMSE × 1000")
    a[0].legend(frameon=False)
    y=pd.read_csv(D/"precision_latency.csv")
    for m,clr in zip(["little","small","base"],["#008676","#6142a5","#17385a"]):
        z=y[y.model==m]
        a[1].scatter(np.arange(5),z.change_pct,label=m.capitalize(),s=30,color=clr)
    a[1].set_xticks(np.arange(5),[r.combo+"\nB"+str(r.batch) for r in z.itertuples()])
    a[1].axhline(0,lw=1,color="#566270")
    a[1].set(title="FP16 vs. BF16 median",ylabel="Latency change (%)",ylim=(-10.5,4.6))
    a[1].legend(frameon=False,ncol=3,fontsize=8,columnspacing=.7,handletextpad=.2,loc="upper center")
    z=pd.read_csv(D/"generalization.csv")
    t=z[(z.combo.str.len()>1)&z.selected].groupby(["batch","plan"]).size().unstack().fillna(0)
    b=np.zeros(len(t))
    for tag,clr in zip(["bucket","dual","pad","serial"],["#008676","#2982b6","#dbab55","#9c8dae"]):
        h=t[tag]/t.sum(axis=1)*100
        a[2].bar(np.arange(len(t)),h,bottom=b,label=tag.capitalize(),color=clr)
        b+=h.values
    a[2].set_xticks(np.arange(len(t)),t.index)
    a[2].set(title="Selected paths by batch size",ylabel="Mixed templates (%)",xlabel="Batch size",ylim=(0,134))
    a[2].legend(ncol=2,frameon=False,fontsize=8,loc="upper center")
    savefig(f,"precision")
def curves(z,g,pol):
    f,aa=plt.subplots(2,2,figsize=(10,6.3))
    zz=z[z.group==g]
    for a,metric,title in zip(aa.flat,["eff","p99","miss","tight_miss"],
                             ["Effective NMSE","All requests · P99 (ms)","Global SLO misses (%)","Tight SLO misses (%)"]):
        for i,p in enumerate(pol):
            r=zz[zz.policy==p]
            a.plot(r.rate,r[metric]*(100 if "miss" in metric else 1),marker="o^sDXv<>"[i],ms=4.7,color=COL[p],
                   lw=2 if p in ("v3","gate") else 1.45,ls="-" if i<4 else "--",label=N[p],zorder=10-i)
        a.set_xticks(sorted(zz.rate.unique()))
        a.set(title=title,xlabel="Nominal requests/s")
        if "miss" in metric:
            a.axhline(1,color="#586472",lw=1,ls=":")
            a.set_yscale("symlog",linthresh=1)
            a.set_ylim(bottom=-.08)
            ticks=[t for t in [0,.5,1,2,5,10,20,50,100] if t<a.get_ylim()[1]]
            a.set_yticks(ticks,[str(t) for t in ticks])
    f.subplots_adjust(top=.87,wspace=.22,hspace=.53)
    f.legend(*aa[0,0].get_legend_handles_labels(),loc="upper center",ncol=len(pol),frameon=False)
    savefig(f,g)
def factorial():
    z=pd.read_csv(R/"effect_intervals.csv")
    f,aa=plt.subplots(1,3,figsize=(11.8,3.6),layout="constrained")
    entries=["split_auto","split_dual","auto_single","auto_gate","interaction"]
    names=["Split | auto","Split | dual","Auto | whole","Auto | gate","Interaction"]
    for a,m,title in zip(aa,["eff","tight_miss","p99"],["NMSE decrease","Tight misses · decrease (pp)","P99 decrease (ms)"]):
        y=z[(z.rate==3000)&(z.metric==m)].set_index("contrast").loc[entries]
        factor=100 if m=="tight_miss" else 1
        a.axvline(0,c="#818f9c",lw=1,ls=":")
        for j,row in enumerate(y.itertuples()):
            col=["#6142a5","#6142a5","#008676","#008676","#17385a"][j]
            a.plot([row.boot025*factor,row.boot975*factor],[j,j],color=col,lw=2)
            a.scatter([row.gain*factor],[j],color=col,s=33)
        a.set_yticks(range(5),names if a==aa[0] else [""]*5)
        a.invert_yaxis()
        a.set(title=title)
        a.tick_params(axis="x",labelsize=8)
        a.locator_params(axis="x",nbins=5)
    savefig(f,"factorial")
def jitter():
    r=pd.read_csv(R/"runs.csv")
    f,aa=plt.subplots(2,2,figsize=(10.6,6.4))
    for row,(g,rate) in enumerate([("B1",3200),("B2",3000)]):
        for col,m in enumerate(["eff","miss"]):
            a=aa[row,col]
            for j,p in enumerate(["edfLittle","v3","gate","guard"]):
                t=r[(r.group==g)&(r.rate==rate)&(r.policy==p)].pivot(index="seed",columns="rep",values=m)
                if m=="miss":t*=100
                x=np.arange(len(t))+.19*(j-1.5)
                a.vlines(x,t.min(axis=1),t.max(axis=1),color=COL[p],alpha=.65)
                a.scatter(x,t.median(axis=1),marker="os^D"[j],color=COL[p],label=N[p],s=23,zorder=4)
            if m=="miss":a.axhline(1,ls=":",lw=1,color="#57616b")
            a.set_xticks(range(len(t)),t.index)
            a.set(title=f"{g} · {rate}/s   /   "+("Effective NMSE" if m=="eff" else "Global SLO misses (%)"))
    f.subplots_adjust(top=.87,hspace=.36,wspace=.2)
    f.legend(*aa[0,0].get_legend_handles_labels(),ncol=4,loc="upper center",frameon=False)
    savefig(f,"jitter")
def probe(z):
    f,aa=plt.subplots(1,3,figsize=(11.8,3.6),layout="constrained")
    tags=["B2 2k","B2 3k","B2 4k","B2 6k","P2 4k"]
    u=z[(z.group!="B1")&(z.policy=="v3")].sort_values(["group","rate"])
    for j,(m,name,c) in enumerate([("b4","B ≥ 4","#17385a"),("b8","B ≥ 8","#008676"),("bucket","Bucket","#d79e4a")]):
        aa[0].bar(np.arange(5)+.245*(j-1),u[m]*100,.24,color=c,label=name)
    aa[0].set_xticks(np.arange(5),tags,rotation=25)
    aa[0].set(title="v3 · batch composition",ylabel="Batches (%)",ylim=(0,105))
    aa[0].legend(frameon=False,fontsize=8,ncol=3,columnspacing=.7)
    for a,m,title in zip(aa[1:],["miss","eff"],["SLO misses (%)","Effective NMSE"]):
        for j,p in enumerate(["v3","dual","pad","shape"]):
            u=z[(z.policy==p)&((z.group=="P2")|((z.group=="B2")&(z.rate.isin([3000,6000]))))].sort_values(["group","rate"])
            a.bar(np.arange(3)+.2*(j-1.5),u[m]*(100 if m=="miss" else 1),.19,label=N[p],color=COL[p])
        a.set_xticks(range(3),["B2 3k","B2 6k","P2 4k"])
        if m=="miss":
            a.set_yscale("symlog",linthresh=1)
            a.axhline(1,color="#586472",lw=1,ls=":")
            a.set_yticks([0,.5,1,3,10,30,100],["0","0.5","1","3","10","30","100"])
            a.set_ylim(0,100)
        else:
            a.set_ylim(0,a.get_ylim()[1]*1.28)
            a.legend(ncol=2,fontsize=8,frameon=False,loc="upper center")
        a.set_title(title)
    savefig(f,"probe")
def regimes(z):
    f,a=plt.subplots(1,3,figsize=(11.8,3.4),layout="constrained")
    for j,g in enumerate(["B1","B2"]):
        u=z[(z.group==g)&(z.policy=="v3")]
        for m,label,c in [("little","Little requests","#008676"),("bypass","Bypass batches","#6142a5"),("pressure","High pressure","#17385a")]:
            a[j].plot(u.rate,u[m]*100,marker="o",ms=4,color=c,label=label)
        a[j].set_xticks(u.rate)
        a[j].set(title=g+" · v3",ylim=(-4,105),ylabel="Share (%)",xlabel="Nominal requests/s")
    a[0].legend(frameon=False,fontsize=8)
    for p,c in [("v3","#b5243a"),("edfLittle","#008676"),("guard","#17385a")]:
        u=z[(z.group=="B2")&(z.policy==p)]
        a[2].plot(u.rate,u.time_nmse,marker="o",ms=4,color=c,label=N[p])
    a[2].axhline(u.lno.iloc[0],ls=":",c="#9c581d",label="Instant LNO")
    a[2].set_xticks(u.rate)
    a[2].set(title="B2 · temporal requests only",ylabel="Effective NMSE",xlabel="Nominal requests/s")
    a[2].legend(frameon=False,fontsize=8)
    savefig(f,"regimes")

if __name__=="__main__":
    fp16()
    if "precision" not in sys.argv:
        z=pd.read_csv(R/"results.csv")
        curves(z,"B1",["v3","gate","edfLittle","guard","little","whole","pool"])
        curves(z,"B2",["v3","gate","edfLittle","guard","little","dual","gateDual","continuous"])
        factorial()
        jitter()
        probe(z)
        regimes(z)
