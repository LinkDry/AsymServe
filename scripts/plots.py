"""Regenerate round-01 diagnostics from measured CSV and labelled simulation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out=Path("reports/01")
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#A2B1BD","axes.titleweight":"bold",
                     "axes.labelcolor":"#2e3b50","text.color":"#182843","axes.titlepad":10})
pal=["#263e66","#0d908a","#d36c37","#8865ab","#b14963"]
batches=[1,2,4,8,16,32]
def finish(f,name):
    for a in f.axes:
        a.grid(axis="y",alpha=.18)
        a.set_axisbelow(True)
    f.savefig(out/(name+".png"),dpi=165,bbox_inches="tight")
    plt.close(f)

def aging():
    h=pd.read_csv(out/"horizons.csv").query('backend=="sdpa"')
    f,axes=plt.subplots(1,2,figsize=(10.2,3.35),layout="constrained")
    for ds,ax in zip(["D17","D18"],axes):
        for j,(size,mode,label) in enumerate([("base","full","Base"),("base","E3","E3"),
                                              ("base","D1","D1"),("small","full","Small")]):
            q=h[(h.dataset==ds)&(h["size"]==size)&(h["mode"]==mode)]
            ax.plot(q.horizon_ms,q.aligned,marker="o",ms=3,color=pal[j],label=label)
            ax.fill_between(q.horizon_ms,q.aligned-q.se_aligned,q.aligned+q.se_aligned,color=pal[j],alpha=.11)
        ax.set(title=f"{ds}  /  aligned forecast",xlabel="Time since last observation (ms)",ylim=(0,1.2))
    axes[0].set_ylabel("Mean NMSE  (linear, lower is better)")
    axes[1].legend(ncol=2,frameon=False,loc="center left",bbox_to_anchor=(.0,.45))
    finish(f,"horizon")

def hardware():
    t=pd.read_csv(out/"latency.csv").query('dataset=="D17" and size=="base" and dtype=="bf16"')
    p=pd.read_csv(out/"shares.csv").query('size=="base" and dtype=="bf16" and backend=="native"')
    f,axes=plt.subplots(1,2,figsize=(10.5,3.7),layout="constrained")
    x=np.arange(6)
    for i,(be,method,label) in enumerate([("native","eager","Eager"),("native","graph","Graph"),
                                           ("sdpa","graph","Graph + SDPA")]):
        q=t[(t.backend==be)&(t.method==method)&(t["mode"]=="full")]
        axes[0].plot(x,q.median_ms,"o-",ms=4,color=pal[i],label=label)
    axes[0].set(title="A    Host-to-host latency",ylabel="Batch median (ms)",ylim=(0,None))
    axes[0].legend(frameon=False)
    bottom=np.zeros(6)
    for label,v,c in [("Enc1–6",p.enc_pct,pal[0]),("Dec1",p.Dec1,pal[2]),("Dec2–4",p.dec_pct-p.Dec1,pal[1]),
                      ("Other",100-p.enc_pct-p.dec_pct,"#dfe6ee")]:
        axes[1].bar(x,v,bottom=bottom,color=c,label=label,width=.7)
        bottom+=v.to_numpy()
    axes[1].set(title="B    GPU time by stage  /  native graph",ylabel="Share of segmented time (%)",ylim=(0,117))
    axes[1].legend(frameon=False,ncol=4,fontsize=8,loc="upper center",columnspacing=.8,handlelength=1.2)
    for ax in axes:
        ax.set_xticks(x,batches)
        ax.set_xlabel("Batch size")
    finish(f,"hardware")
    f,ax=plt.subplots(figsize=(8.4,3.6),layout="constrained")
    modes=["heads","ffn","both","E3","D1","E3D1"]
    x=np.arange(len(modes))
    for i,(method,b,col,label) in enumerate([("graph",1,"flops_saved_pct","FLOPs"),("eager",1,"saved_pct","Eager B1"),
                                              ("graph",1,"saved_pct","Graph B1"),("graph",32,"saved_pct","Graph B32")]):
        v=t[(t.backend=="native")&(t.batch==b)&(t.method==method)].set_index("mode").loc[modes,col]
        ax.bar(x+(i-1.5)*.19,v,.18,color=pal[i],label=label)
    ax.axhline(0,lw=.75,color="#182843")
    ax.set_xticks(x,["Half heads","Half FFN","Both","E3","D1","E3 + D1"])
    ax.set(title="Base BF16  /  D17  /  reduction vs. full at matched batch",ylabel="Reduction (%)")
    ax.legend(frameon=False,ncol=2,fontsize=9)
    finish(f,"cuts")

def queue():
    sim=pd.read_csv(out/"replay.csv")
    live=pd.read_csv(out/"live.csv")
    f,axes=plt.subplots(2,2,figsize=(10.6,6.4),layout="constrained")
    for col,(ds,b) in enumerate([("D17",4),("D18",8)]):
        for row,(metric,label) in enumerate([("p99","P99 latency (ms, log scale)"),("nmse_zero","Effective NMSE (zero on expiry)")]):
            ax=axes[row,col]
            for i,(model,name) in enumerate([("full","Base"),("E3","E3"),("switch","Switch"),("small","Small")]):
                for idx,data in enumerate([sim,live]):
                    q=data[(data.dataset==ds)&(data.cap==b)&(data.policy==model)]
                    if idx:
                        ax.scatter(q.rate,q[metric],color=pal[i],s=30,edgecolor="white",linewidth=.6,zorder=4)
                    else:
                        ax.plot(q.rate,q[metric],lw=1.8,color=pal[i],label=name,ls="--" if i==2 else "-")
            if row==0:
                ax.set_yscale("log")
                ax.set_title(f"{ds}  /  max batch {b}")
                ax.axhline(4 if col==0 else 12,lw=.8,color="#728195",ls=":")
            else:
                ax.set(xlabel="Offered requests / second",ylim=(0,1.07))
            if col==0:
                ax.set_ylabel(label)
    axes[0,0].legend(frameon=False,ncol=2,fontsize=9)
    f.suptitle("Poisson load    ·    Lines = discrete-event replay    ·    Dots = paced GPU runs",fontsize=12)
    finish(f,"queue")

if __name__=="__main__":
    aging()
    hardware()
    queue()
