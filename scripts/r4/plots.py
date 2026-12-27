"""All figures read only derived CSV. Axes show observed data without smoothing across rates."""
from analyze import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a96a8",
 "text.color":"#152e43","axes.titlecolor":"#152e43","axes.labelcolor":"#152e43","axes.titleweight":"bold","axes.titlepad":7,
 "xtick.color":"#32475a","ytick.color":"#32475a","legend.frameon":False})
labels={"noShed":"Default","sloOnly":"SLO","v4":"Fresh","edfLittle":"EDF Little","little":"FIFO Little",
 "noDual":"Dual","noPad":"Pad","noShape":"Same shape","guard":"Guard","whole":"Whole","pool":"Pool","base":"Base"}
colors=dict(zip(labels,"#d13b40 #197fb5 #048270 #1d3757 #ad7e37 #7957ad #547c2a #6c604b #e48125 #5c9bbf #88526a #584d68".split()))
primary=["noShed","edfLittle","guard","little","noDual"]
def legend(f,a,n=6):
    f.legend(*a.get_legend_handles_labels(),loc="upper center",ncol=n,fontsize=9)
def savefig(f,tag):
    for a in f.axes:
        if a.get_label()=="<colorbar>":continue
        a.set_axisbelow(True)
        a.grid(axis="y",alpha=.2)
    f.savefig(D/(tag+".png"),dpi=155,bbox_inches="tight")
    plt.close(f)
def line(a,v,x,y,ps,scale=1,mark=True):
    for i,p in enumerate(ps):
        t=v[v.policy==p].sort_values(x)
        a.plot(t[x],scale*t[y],marker="os^vDX<>h"[i] if mark else None,ms=4,lw=2 if i==0 else 1.15,
            color=colors[p],ls="-" if i in (0,1,2) else "--",label=labels[p],zorder=10-i)
    if mark:a.set_xticks(sorted(v[x].unique()))
def matrix():
    t=read("matrix")
    f,aa=plt.subplots(4,3,figsize=(12,10))
    for i,g in enumerate(["B1","B2","P2U","P2M"]):
        sub=t[t.group==g]
        for j,(k,title) in enumerate([("eff","Effective NMSE"),("miss","Business misses (%)"),("p99","P99 (ms)")]):
            a=aa[i,j]
            line(a,sub,"rate",k,primary+["v4"],100 if j==1 else 1)
            if j==1:
                a.axhline(1,ls=":",color="#818181");a.set_yscale("symlog",linthresh=1)
                ticks=[v for v in [0,.5,1,2,5,10,20,50] if v<=a.get_ylim()[1]]
                a.set_yticks(ticks,list(map(str,ticks)))
            if not i:a.set_title(title)
            if not j:a.set_ylabel(g,weight="bold")
            if i==3:a.set_xlabel("Offered requests/s")
    legend(f,aa[0,0]);f.subplots_adjust(hspace=.28,wspace=.24,top=.92)
    savefig(f,"matrix")
def traces():
    data=read("trace_series")
    for g in ["T0","T1","T2"]:
        t=data[(data.group==g)&(data.seed==10611)].copy()
        t["s"]=t.end_ms/1000
        f,aa=plt.subplots(4,1,figsize=(11.4,7.5),sharex=True,gridspec_kw={"height_ratios":[.85,1,1.12,1]})
        a=t[t.policy=="noShed"]
        aa[0].fill_between(a.s,0,a.rps,color="#cee0ee")
        aa[0].plot(a.s,a.rps,color="#244a66",lw=1.5)
        aa[0].set_title({"T0":"Asynchronous","T1":"1 ms reports","T2":"2 ms reports"}[g]+"   |   Azure Code + Conversation   ·   250 ms windows / 50 ms step",loc="left")
        aa[0].set_ylabel("Requests/s")
        aa[1].stackplot(a.s,a.little,a.small,a.base,colors=["#b6d7d6","#498e9e","#224b6a"],labels=["Little","Small","Base"])
        aa[1].plot(a.s,a.bucket,color="#b8324b",label="Bucket",lw=1.8)
        aa[1].set(ylim=(0,1),ylabel="Request share")
        aa[1].legend(ncol=4,loc="lower right",bbox_to_anchor=(1,1),borderaxespad=0)
        for i,k in enumerate(["p99","eff"]):
            line(aa[i+2],t,"s",k,["noShed","guard","little","noDual"],mark=False)
            aa[i+2].set_ylabel(["P99 (ms)","Effective NMSE"][i])
        aa[2].legend(ncol=4,loc="lower right",bbox_to_anchor=(1,1),borderaxespad=0)
        aa[-1].set(xlabel="Time since first scheduled arrival (s)",xlim=(.25,10))
        f.subplots_adjust(hspace=.34)
        savefig(f,g)
def ladder():
    z=read("matrix").set_index(["group","rate","policy"])
    pairs=[("fifoDual","edfDual"),("edfDual","edfLittle"),("edfLittle","noShed"),("blind","noShed"),
           ("noShadow","noShed"),("noShed","sloOnly"),("noShed","v4")]
    steps=["EDF","Selector","Utility + shadow","Features","Shadow","SLO contract","Fresh contract"]
    rows=[]
    f,aa=plt.subplots(1,2,figsize=(12,4.6))
    for j,metric in enumerate(["eff","miss"]):
        values=[]
        for i,(a,b) in enumerate(pairs):
            v=[]
            for g,r in POINTS:
                m=z.loc[(g,r,a),metric];n=z.loc[(g,r,b),metric]
                v.append(100*(m-n)/(m if j==0 else 1))
                rows.append([g,r,a,b,metric,m,n,v[-1]])
            values.append(v)
        ax=aa[j]
        cap=np.percentile(np.abs(values),95)
        ax.imshow(values,aspect="auto",cmap="RdBu",vmin=-cap,vmax=cap)
        ax.set_yticks(range(7),steps if not j else [""]*7)
        ax.set_xticks(range(7),[g+"\n"+str(r) for g,r in POINTS],fontsize=8)
        ax.set_title(["NMSE reduction (%)","Miss reduction (percentage points)"][j])
        for i,v in enumerate(values):
            for k,y in enumerate(v):ax.text(k,i,f"{y:.2f}",ha="center",va="center",color="white" if abs(y)>cap*.55 else "#112233",fontsize=8)
    save(pd.DataFrame(rows,columns="group rate prior new metric prior_value new_value reduction".split()),"effects")
    f.subplots_adjust(wspace=.06)
    savefig(f,"ladder")
def other():
    t=read("contend")
    f,aa=plt.subplots(3,3,figsize=(11,7.8))
    for i,(g,r) in enumerate([("B1",2000),("B2",3000),("P2M",4000)]):
        for j,(key,label) in enumerate([("eff","Effective NMSE"),("miss","Business misses (%)"),("p99","P99 (ms)")]):
            a=aa[i,j];line(a,t[t.group==g],"rep",key,primary,100 if j==1 else 1)
            if not i:a.set_title(label)
            if not j:a.set_ylabel(f"{g}   {r}/s")
            if i==2:a.set_xlabel("Target background demand (%)")
    legend(f,aa.flat[0]);f.subplots_adjust(top=.9,hspace=.28,wspace=.25)
    savefig(f,"contend")
    t=read("power")
    f,aa=plt.subplots(1,3,figsize=(12,4))
    ps=["noShed","edfLittle","little","guard","base","noDual"]
    for a,(key,label) in zip(aa,[("watts","Board power (W)"),("mj","mJ per valid request"),("valid_j","Valid requests / J")]):
        for j,p in enumerate(ps):
            x=t[t.policy==p].sort_values("rate")
            a.bar(np.arange(3)+(j-2.5)*.13,x[key],width=.125,label=labels[p],color=colors[p])
        a.set_xticks(range(3),["B1\n1200","B1\n2600","P2M\n4000"])
        a.set_title(label)
        if key=="mj":a.set_yscale("log")
    legend(f,aa[0]);f.subplots_adjust(top=.78,wspace=.25)
    savefig(f,"power")
    t=read("zf")
    f,aa=plt.subplots(1,3,figsize=(12,4.3))
    for a,(key,label) in zip(aa,[("eff","Individual effective NMSE"),("complete","Complete quartets (%)"),("se","Time-aligned sum SE (bit/s/Hz)")]):
        line(a,t,"rate",key,["noShed","guard","edfLittle","pool","base","v4"],100 if key=="complete" else 1)
        a.set_title(label);a.set_xlabel("Offered requests/s")
    legend(f,aa[0]);f.subplots_adjust(top=.8,wspace=.25)
    savefig(f,"zf")
    t=read("offset")
    f,aa=plt.subplots(1,3,figsize=(12,4.3))
    ps=["noShed","edfLittle","guard","whole"]
    for a,(key,label) in zip(aa,[("eff","Per-request NMSE"),("common_nmse","Common-frame NMSE"),("se","Time-aligned sum SE (bit/s/Hz)")]):
        for j,p in enumerate(ps):
            x=t[t.policy==p].sort_values(["group","rate"])
            a.bar(np.arange(4)+(j-1.5)*.19,x[key],width=.18,label=labels[p],color=colors[p])
        a.set_xticks(range(4),["0 µs\n1200","0 µs\n2400","300 µs\n1200","300 µs\n2400"])
        a.set_title(label)
    legend(f,aa[0]);f.subplots_adjust(top=.80,wspace=.26)
    savefig(f,"offset")
if __name__=="__main__":
    matrix();ladder();traces();other()
