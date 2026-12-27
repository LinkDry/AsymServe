"""Figures from measured records only, no smoothing of queue outcomes."""
from calibrate import OUT, pd, np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#9faebd","axes.titleweight":"bold","text.color":"#1b344b","axes.titlecolor":"#1b344b",
    "axes.labelcolor":"#263d52","axes.titlepad":8})
def read(n):
    return pd.read_csv(OUT/(n+".csv"))
def finish(f,name):
    for ax in f.axes:ax.grid(axis="y",alpha=.16)
    f.savefig(OUT/(name+".png"),dpi=160,bbox_inches="tight")
    plt.close(f)
sizes=["little","small","base"]
pol=sizes+["whole","guard","pool","asym"]
colors=["#3478ad","#00a087","#864e92","#b79a34","#5a6270","#a66643","#d6383f"]
def queue():
    z=read("results")
    for g in "AB":
        f,axes=plt.subplots(2,2,figsize=(10,6))
        for ax,metric,label in zip(axes.flat,["eff","p99","miss","goodput"],["Effective NMSE","P99 latency (ms)","SLO misses (%)","On-time throughput (req/s)"]):
            for i,p in enumerate(pol):
                v=z[(z.group==g)&(z.policy==p)]
                a=v[metric]*(100 if metric=="miss" else 1)
                ax.plot(v.rate,a,marker="os^DvXP"[i],color=colors[i],label=p.title(),lw=2.4 if i==6 else 1.35,ls="--" if i<3 else "-",ms=5)
            if metric=="p99":ax.set_yscale("log")
            if metric=="miss":
                ax.set_yscale("symlog",linthresh=1)
                ax.axhline(1,color="#888",ls=":")
                ax.set_yticks([0,.5,1,5,20,100],["0","0.5","1","5","20","100"])
            ax.set_xticks(v.rate)
            ax.set(ylabel=label,xlabel="Nominal arrival rate (req/s)")
        f.subplots_adjust(top=.89,wspace=.28,hspace=.38)
        f.legend(*axes[0,0].get_legend_handles_labels(),ncol=7,frameon=False,loc="upper center")
        finish(f,"queue_"+g)
def profiles():
    z=read("profile")
    d=z[(z.feature=="score")&z.group.str.contains("-")].sort_values("gain").reset_index(drop=True)
    f,axs=plt.subplots(1,3,figsize=(11.6,6),sharey=True,layout="constrained")
    for ax,key,title in zip(axs,["gain","negative","auc"],["Small minus Base NMSE","Upgrade harms (%)","Top-quartile AUC"]):
        value=d[key]*(100 if key=="negative" else 1)
        ax.barh(d.index,value,color=np.where(d.gain<0,colors[-1],colors[0]),height=.63)
        ax.set(title=title)
        if key=="auc":
            ax.axvline(.5,color="k",lw=.9,ls=":")
            ax.set_xlim(0,1)
        if key=="gain":ax.axvline(0,color="k",lw=.6)
    axs[0].set_yticks(d.index,d.group.str.replace("temporal","T").str.replace("fre","F"))
    finish(f,"profile")
def age():
    z=read("age")
    f,axs=plt.subplots(2,4,figsize=(11.3,5.2),layout="constrained")
    for ax,(ds,v) in zip(axs.flat,z.groupby("ds")):
        for i,s in enumerate(sizes):
            a=v[v["size"]==s]
            ax.plot(a.k,a["mean"],color=colors[i],label=s.title(),marker="o",ms=4)
        ax.set_xticks([1,2,3,4])
        ax.set(title=ds+"  /  "+str(a.ms.max())+" ms",ylim=(0,None))
    axs.flat[-1].axis("off")
    axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc="center",frameon=False)
    f.supxlabel("Frame after the last observation   /   titles show full horizon")
    f.supylabel("Frame NMSE")
    finish(f,"age")
def runtime():
    z=read("generalization")
    b=read("cpu")
    f,axs=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    for i,p in enumerate(["serial","pad","dual","bucket","picked_us"]):
        y=z.groupby("batch")[p].mean()
        axs[0].plot(y.index,y,marker="o",ms=4,color=colors[i if i<4 else 6],label=p if i<4 else "selector")
    axs[0].legend(frameon=False,ncol=2,fontsize=8)
    axs[0].set(title="Independent graph retest",xlabel="Total batch",ylabel="Mean of medians (us)")
    u=b[(b.group=="B")&(b.policy=="asym")]
    for i,k in enumerate(["mixed","bucket","b8"]):
        axs[1].plot(u.rate,u[k]*100,label=["Multi-shape","Bucket path","Batch >= 8"][i],color=colors[i],marker="o")
    axs[1].set(title="Live dispatch mix",xlabel="Arrival rate (req/s)",ylabel="Share of batches (%)")
    axs[1].legend(frameon=False,fontsize=8)
    t=read("results")
    for i,p in enumerate(["shape","dual","bucket","asym"]):
        a=t[(t.group=="B")&(t.policy==p)]
        axs[2].plot(a.rate,a.eff,marker="o",ms=4,color=colors[i if i<3 else 6],label=p)
    axs[2].legend(frameon=False)
    axs[2].set(title="Live path ablation",xlabel="Arrival rate (req/s)",ylabel="Effective NMSE")
    finish(f,"runtime")
def extra():
    s=read("extra/seeds")
    f,axs=plt.subplots(1,3,figsize=(12,4.05))
    names=["staticpool","static","asym","guard","hybrid","little"]
    for ax,rate in zip(axs,[1200,2000,3200]):
        for j,policy in enumerate(names):
            t=s[(s.rate==rate)&(s.policy==policy)]
            col=colors[[5,2,6,4,1,0][j]]
            ax.scatter(t.p99,t.eff,color=col,s=18,alpha=.45)
            ax.scatter(t.p99.mean(),t.eff.mean(),color=col,marker="os^DPv"[j],s=78,label=policy,edgecolor="white",linewidth=.6)
        ax.set(title=f"{rate:,} requests/s",xlabel="P99 (ms)",xscale="log",yscale="log")
        from matplotlib.ticker import MaxNLocator,FixedLocator,FormatStrFormatter,NullFormatter
        for axis,vals in [(ax.xaxis,[1.2,1.5,2,3,4,5,7,10,12]),(ax.yaxis,[.08,.09,.10,.11,.12,.15,.2,.3,.4,.5,.7,.9])]:
            axis.set_major_locator(FixedLocator(vals))
            axis.set_major_formatter(FormatStrFormatter("%g"))
            axis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=8)
    axs[0].set_ylabel("Effective NMSE")
    f.legend(*axs[0].get_legend_handles_labels(),ncol=6,loc="upper center",frameon=False)
    f.subplots_adjust(top=.80,bottom=.16,wspace=.28,left=.07,right=.98)
    finish(f,"control")
if __name__=="__main__":
    extra()
    profiles()
    age()
    queue()
    runtime()
