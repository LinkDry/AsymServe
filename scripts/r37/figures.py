from analyze import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#9faeba","text.color":"#172e47","axes.titlecolor":"#172e47","axes.labelcolor":"#172e47",
    "axes.titlepad":8,"axes.titleweight":"bold","xtick.color":"#273e55","ytick.color":"#273e55"})
names={"v4":"v4","noShed":"No shed","edfShed":"EDF Little + shed","edfLittle":"EDF Little","little":"FIFO Little","guard":"Guard",
       "fifoShed":"FIFO + shed","sloOnly":"SLO only","dual":"Dual","pad":"Pad","shape":"Same shape","noDual":"Dual","noPad":"Pad","noShape":"Same shape"}
colors={"v4":"#c33641","noShed":"#17395b","edfShed":"#137f6f","edfLittle":"#73b6a6","guard":"#7249ae","little":"#cf861d",
        "fifoShed":"#9a7446","sloOnly":"#3b78be","dual":"#2783bc","pad":"#ac8232","shape":"#78538b",
        "noDual":"#2783bc","noPad":"#ac8232","noShape":"#78538b"}
def export(f,name):
    for a in f.axes:
        a.set_axisbelow(True)
        a.grid(axis="y",color="#bed0de",alpha=.35)
    f.savefig(D/(name+".png"),bbox_inches="tight",dpi=150)
    plt.close(f)
def axis_rate(a):
    a.set_yscale("symlog",linthresh=1)
    a.axhline(1,color="#627083",ls=":",lw=1)
    a.set_ylim(bottom=-.05)
    ticks=[x for x in [0,.5,1,2,5,10,20,50,100] if x<=a.get_ylim()[1]]
    a.set_yticks(ticks,list(map(str,ticks)))
def draw(a,sub,pol,metric,label,percent=False):
    for i,p in enumerate(pol):
        z=sub[sub.policy==p].sort_values("rate")
        if z.empty:continue
        a.plot(z.rate,z[metric]*(100 if percent else 1),color=colors[p],lw=2.2 if p in ("v4","noShed") else 1.4,
               marker="os^DvX><"[i],ms=4.5,ls="-" if i<3 else "--",label=names[p],zorder=10-i)
    a.set_xticks(sorted(sub.rate.unique()))
    a.set(title=label,xlabel="Nominal requests/s")
    if metric in ("miss","tight_miss"):axis_rate(a)
def queue(t,g):
    sub=t[t.group==g]
    pol=["v4","noShed","edfShed","edfLittle","guard","little","fifoShed","sloOnly"]
    f,aa=plt.subplots(2,2,figsize=(11.6,6.6))
    for ax,m,label in zip(aa.flat,["eff","miss","tight_miss","gpu99"],["Effective NMSE","Strict misses (%)","Tight misses (%)","GPU-completed requests · P99 (ms)"]):
        draw(ax,sub,pol,m,label,"miss" in m)
    f.subplots_adjust(wspace=.22,hspace=.5,top=.88)
    f.legend(*aa.flat[0].get_legend_handles_labels(),loc="upper center",frameon=False,ncol=len(pol),columnspacing=1.25)
    export(f,g)

def paths(t,g):
    sub=t[t.group==g]
    f,aa=plt.subplots(2,2,figsize=(10.6,6.5))
    for a,m,label in zip(aa.flat,["eff","miss","phys_loss","gpu99"],["Effective NMSE","Strict misses (%)","Temporal window lost · all requests (%)","GPU-completed requests · P99 (ms)"]):
        draw(a,sub,["v4","noShed","dual","pad","shape","edfShed","guard"],m,label,m in ("miss","phys_loss"))
    f.subplots_adjust(wspace=.24,hspace=.5,top=.88)
    f.legend(*aa.flat[0].get_legend_handles_labels(),loc="upper center",ncol=7,frameon=False)
    export(f,g)

def ledger():
    z=pd.read_csv(R/"changes.csv")
    z=z[(z.target=="v4")&(z.ref=="noShed")].sort_values(["group","rate"])
    f,aa=plt.subplots(1,2,figsize=(11.8,5.4),gridspec_kw={"width_ratios":[1.65,1.]})
    y=np.arange(len(z))
    for i,a in enumerate(aa):
        if i==0:
            a.barh(y,z.saved,color="#098274",label="Miss → success")
            left=np.zeros(len(z))
            for c,l,col in [("new_shed_expired","On time, expired → shed","#e8a03c"),
                            ("new_shed_fresh","Valid → shed","#c6494e"),("new_late","On time → late GPU","#9276b5")]:
                a.barh(y,-z[c],left=left,color=col,label=l)
                left-=z[c].values
            a.set_title("Paired strict outcomes · v4 vs. no shed")
        else:
            for off,c,l,col in [(-.16,z.saved-z.lost,"All","#214a6c"),(.16,z.tight_saved-z.tight_lost,"Tight","#098274")]:
                a.barh(y+off,c,height=.31,color=col,label=l)
            a.set_title("Net change in successes")
        a.axvline(0,color="#677785",lw=1)
        a.set_yticks(y,[f"{g}  {r}" for g,r in zip(z.group,z.rate)] if i==0 else [""]*len(z))
        a.invert_yaxis()
        a.set_xlabel("Request count across 18 runs")
        a.legend(fontsize=8,ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.13))
    f.subplots_adjust(wspace=.12,bottom=.17)
    export(f,"ledger")

def fallback(t):
    z=t[t.policy=="v4"].sort_values(["group","rate"])
    x=np.arange(len(z))
    f,aa=plt.subplots(2,1,figsize=(11.7,5.4),layout="constrained")
    for col,n,k in [("#008676","In-window LNO","total_in_frame_n"),("#81599e","All temporal shed","total_fallback_n"),
                    ("#b38b36","All shed","total_shed_n")]:
        aa[0].plot(x,z[k]/162,marker="o",label=n,color=col)
    aa[0].legend(frameon=False,ncol=3,loc="upper left")
    aa[0].set(ylabel="All requests (%)",title="v4 · actual shed counts across all repeats")
    aa[0].set_xticks(x,[""]*len(x))
    for off,k,c,label in [(-.18,"raw_eff","#17395b","Strict"),(.18,"raw_aux","#c6494e","LNO at the shed frame")]:
        aa[1].bar(x+off,z[k],.35,color=c,label=label)
    aa[1].legend(frameon=False,ncol=2,loc="upper left")
    aa[1].set_xticks(x,[f"{g}\n{r}" for g,r in zip(z.group,z.rate)])
    aa[1].set(ylabel="Effective NMSE",title="All-request mean · no re-execution")
    for a in aa:
        for l in [4.5,8.5,13.5]:a.axvline(l,color="#acbac7",ls=":",lw=1)
    export(f,"lno")

def factorial(t):
    f,aa=plt.subplots(2,3,figsize=(11.5,6.4),sharex=True,sharey="col")
    t=t[(t.group=="P2U")&(t.rate>=4000)]
    for i,ps in enumerate([["noShed","noDual","noPad","noShape"],["v4","dual","pad","shape"]]):
        for j,(m,label) in enumerate([("eff","Effective NMSE"),("p99","P99 (ms)"),("run_pass","Runs meeting 99% SLO")]):
            a=aa[i,j]
            for p,tag,mark in zip(ps,["v4","dual","pad","shape"],"os^D"):
                z=t[t.policy==p].sort_values("rate")
                a.plot(z.rate,z[m],marker=mark,ms=5,lw=2,color=colors[tag],label="Auto" if tag=="v4" else names[tag])
            if not i:a.set_title(label)
            else:a.set_xlabel("Nominal requests/s")
            if not j:a.set_ylabel(["Without shedding","With shedding"][i],fontweight="bold")
            if j==2:a.set_yticks([0,3,6,9,12,15,18])
            if j==1:a.axhline(5,ls=":",color="#789")
            a.set_xticks([4000,5000,6000])
    f.legend(*aa[0,0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False)
    f.subplots_adjust(wspace=.23,hspace=.16,top=.87)
    export(f,"factorial")

def counts(t):
    f,aa=plt.subplots(2,2,figsize=(10.8,6.6),layout="constrained")
    for g,a in zip(["B1","B2","P2U","P2M"],aa.flat):
        pol=["v4","noShed","edfShed","edfLittle","guard","little","fifoShed","sloOnly"] if g[0]=="B" else ["v4","noShed","dual","pad","shape","edfShed","guard","sloOnly"]
        if g=="P2U":pol+=["noDual","noPad","noShape"]
        sub=t[t.group==g].pivot(index="policy",columns="rate",values="run_pass").loc[pol]
        a.imshow(sub.values,aspect="auto",cmap="GnBu",vmin=0,vmax=18)
        for i,row in enumerate(sub.values):
            for j,v in enumerate(row):
                a.text(j,i,str(int(v)) if np.isfinite(v) else "–",ha="center",va="center",color="white" if v>=12 else "#19344e",fontsize=8)
        a.set_xticks(np.arange(len(sub.columns)),sub.columns)
        a.set_yticks(np.arange(len(pol)),[names[p]+(" w/o shed" if p in ("noDual","noPad","noShape") else "") for p in pol],fontsize=8)
        a.set_title(g+" · runs meeting 99% SLO (of 18)")
    export(f,"pass")
if __name__=="__main__":
    t=pd.read_csv(R/"results.csv")
    for g in ("B1","B2"):queue(t,g)
    for g in ("P2U","P2M"):paths(t,g)
    counts(t);ledger();fallback(t);factorial(t)
