"""Round 02 measured results. Pareto panels use independent vertical scales."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from summary2 import read,OUT

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#9faebd","axes.titleweight":"bold","text.color":"#1b344b",
    "axes.labelcolor":"#263d52","axes.titlepad":6})
C=["#23517b","#008679","#cc5d2c","#8051a7","#c43355","#929dba"]
S=["tiny","little","small","base","large"]
def finish(f,name):
    for a in f.axes:
        a.grid(axis="y",alpha=.16)
        a.set_axisbelow(True)
    f.savefig(OUT/(name+".png"),dpi=145,bbox_inches="tight")
    plt.close(f)

def front(gen):
    df=read("spectrum")
    df=df[df.gen==gen]
    if gen=="v1":
        pairs=[("D"+str(i),task,.5) for i in range(1,19) for task in ("temporal","fre")]
        nr,nc=6,6
    else:
        pairs=list(df[["ds","task","mask"]].drop_duplicates().itertuples(index=False,name=None))
        nr,nc=7,4
    f,axes=plt.subplots(nr,nc,figsize=(nc*3.1,nr*2.05))
    for ax,(ds,t,m) in zip(axes.flat,pairs):
        sub=df[(df.ds==ds)&(df.task==t)&(df["mask"]==m)]
        for (batch,d),marker in zip(sub.groupby("batch"),"os^D"):
            good=d[d.front]
            ax.plot(good["median"]/1000,good.nmse,lw=1,color="#8a99a8",alpha=.72)
            for _,r in d.iterrows():
                color=C[S.index(r["size"])]
                ax.scatter(r["median"]/1000,r.nmse,marker=marker,s=27,lw=1,edgecolor=color,
                           facecolor=color if r.front else "white",zorder=3)
        ax.set_xscale("log")
        ax.tick_params(labelsize=8)
        ax.set_xticks([.3,1,3,10] if gen=="v1" else [.3,1,3],["0.3","1","3","10"] if gen=="v1" else ["0.3","1","3"])
        ax.set_title(ds+"  /  "+({"temporal":"Time","fre":"Freq","CE":"CE"}[t])+
                     (f"  {m:.0%}" if m else ""),fontsize=10)
    handles=[Line2D([],[],marker="o",ls="",color=c,label=s.title()) for c,s in zip(C,S[:5 if gen=="v1" else 4])]
    handles+=[Line2D([],[],marker=m,ls="",color="#566575",label=f"B={b}") for m,b in zip("os^D",[1,4,8,16])]
    f.suptitle(("WiFo v1" if gen=="v1" else "WiFo-2 Dense")+"    /    filled points form the frontier at each batch size",y=.997)
    f.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.981),ncol=len(handles),frameon=False)
    f.supxlabel("Host-to-host batch median (ms, log scale)     /     lower left is better",y=.001)
    f.supylabel("Window NMSE    /    separate scale per panel",x=.001)
    f.subplots_adjust(top=.925,bottom=.05,left=.065,right=.989,wspace=.34,hspace=.5)
    finish(f,"pareto_"+gen)

def gaps():
    a=read("v1_gaps").assign(gen="v1")
    b=read("v2_gaps").query("mask==0.25").assign(gen="v2")
    cases=[(a,"D10","temporal"),(a,"D17","temporal"),(b,"D17","temporal"),
           (b,"D19","temporal"),(b,"D19","fre"),(b,"Argos_56","fre")]
    f,axs=plt.subplots(1,2,figsize=(11.5,3.9),layout="constrained",sharey=True)
    labels=[]
    for i,(table,d,t) in enumerate(cases):
        r=table[(table.ds==d)&(table.task==t)&(table.source=="small")&(table.target=="base")].iloc[0]
        labels.append(r.gen+"  "+d+"  "+("T" if t=="temporal" else "F"))
        axs[0].plot([r.q10,r.q90],[i,i],color=C[0],lw=3)
        axs[0].plot(r.gap,i,"o",color=C[2],mec="white",ms=8)
        axs[1].plot([.5,r.auc],[i,i],lw=3,color=C[1])
        axs[1].plot(r.auc,i,"o",color=C[1])
        axs[1].text(r.auc+.015,i,f"{r.auc:.3f}",va="center")
    axs[0].set_yticks(range(len(labels)),labels)
    axs[0].set_ylim(len(labels)-.5,-.5)
    axs[0].axvline(0,color="gray",ls=":")
    axs[0].set(title="A   Small minus Base  /  P10–P90 and mean",xlabel="Per-window gain in linear NMSE")
    axs[1].set(title="B   Predicting top-quartile gain",xlabel="Held-out AUC",xlim=(.48,1.02))
    finish(f,"groups")

def depth():
    z=read("depth_summary")
    f,axes=plt.subplots(1,2,figsize=(11.2,4.05),layout="constrained")
    for a,s in zip(axes,["small","base"]):
        for i,(size,e,d) in enumerate([("tiny",6,4),("little",6,4),("small",6,4),("base",6,4),(s,2,1),(s,3,1),(s,3,2)]):
            p=z[(z["size"]==size)&(z.enc==e)&(z.dec==d)]
            a.plot(range(4),p["median"]/1000,color=(C+["#94611d"])[i],marker="o",ms=4,ls="--" if i<4 else "-",
                   label=size.title() if i<4 else f"E{e}D{d}")
        a.set_xticks(range(4),["1","4","8","16"])
        a.set(title=s.title()+" backbone  /  D17",xlabel="Batch size",ylim=(0,5.25))
        a.legend(ncol=2,frameon=False,fontsize=9,loc="upper left")
    axes[0].set_ylabel("Median wall time (ms)")
    finish(f,"depth")

def kd():
    z=read("kd_results")
    f,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for a,ds in zip(axes,["D17","D18"]):
        u=z[(z.ds==ds)&z.arm.isin(["uniform","protected"])]
        labels=["S 2+1","S 3+2","B 3+1","B 6+1"]
        for i,(phase,arm,label) in enumerate([("pre","protected","Initial"),("post","protected","Protected"),
                                                  ("post","uniform","Uniform")]):
            v=u[(u.phase==phase)&(u.arm==arm)]
            a.bar(np.arange(len(v))+.22*(i-1),v.nmse,.21,color=[C[5],C[1],C[2]][i],label=label)
        keep=read("keep14_results").query('ds==@ds and phase=="post"').nmse.item()
        a.scatter([1],[keep],marker="D",s=46,color=C[4],edgecolor="white",label="S 3+2 (D1,4)",zorder=4)
        orig=read("v1_accuracy").query('ds==@ds and task=="temporal"').set_index("size")
        for j,name in enumerate(["tiny","small"]):
            a.axhline(orig.loc[name,"nmse"],color=C[3*j],ls="--",label=name.title())
        a.set_xticks(range(4),labels)
        a.set(title=ds+"    /    256 updates",ylim=(0,1.35))
        a.legend(fontsize=8,frameon=False,ncol=3)
    axes[0].set_ylabel("Window NMSE")
    finish(f,"distill")

def student_front():
    f,axes=plt.subplots(2,4,figsize=(12,5.6),sharey=True)
    ref=read("spectrum").query('gen=="v1" and task=="temporal" and size!="large"')
    kd=read("kd_front").query('vs=="tiny"')
    for row,ds in enumerate(["D17","D18"]):
        for a,b in zip(axes[row],[1,4,8,16]):
            v=ref[(ref.ds==ds)&(ref.batch==b)].sort_values("median")
            a.plot(v["median"]/1000,v.nmse,"o--",color=C[0],lw=1,ms=5,label="Tiny → Little → Small → Base")
            u=kd[(kd.ds==ds)&(kd.batch==b)]
            for j,r in enumerate(u.itertuples()):
                label=f"{r.size[0].upper()} {r.enc}+{r.dec}" if r.arm!="keep14" else "S 3+2 (D1,4)"
                a.scatter(r.median/1000,r.nmse,color=C[j+1],marker="^svDP"[j],s=52,label=label,zorder=3)
            a.set(title=f"{ds}   /   B={b}",xscale="log",ylim=(.25,.82))
            a.tick_params(labelsize=8)
            a.set_xticks([.25,.5,1] if b==1 else ([.5,1,2] if b<16 else [1,2,4,8]))
            a.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    f.legend(*axes[0,0].get_legend_handles_labels(),ncol=6,loc="upper center",frameon=False,fontsize=9)
    f.supylabel("Window NMSE",x=.03)
    f.supxlabel("Host-to-host median (ms, log scale)")
    f.subplots_adjust(top=.86,hspace=.46,left=.09,right=.99,bottom=.13)
    finish(f,"student_front")

def runtime():
    z=read("runtime_summary")
    f,axes=plt.subplots(1,3,figsize=(12.2,3.9),layout="constrained")
    for a,(g,m,title) in zip(axes,[("v1","E3+base","v1  /  E3 + Base"),
            ("v1","D17+D8","v1  /  equal length"),("v2","RM_070703+D18","v2  /  length ratio 1 : 4")]):
        u=z[(z.gen==g)&(z.mix==m)]
        for i,(plan,v) in enumerate(u.groupby("plan")):
            a.plot(range(3),v["median"]/1000,color=C[i],marker="o",ms=4,label=plan.replace("_"," "))
        a.set_xticks(range(3),[4,8,16])
        a.set(title=title,xlabel="Total batch",ylim=(0,u["median"].max()/1000*1.5))
        a.legend(fontsize=8,ncol=2,frameon=False,loc="upper left",columnspacing=.7,handlelength=1.5)
    axes[0].set_ylabel("Host-to-host median (ms)")
    finish(f,"runtime")

if __name__=="__main__":
    front("v1")
    front("v2")
    depth()
    gaps()
    kd()
    student_front()
    runtime()
