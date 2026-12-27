"""Post-measurement diagnostics only. Keep repeated executions clustered by traffic seed."""
from analyze import D,K,J,L,pd,np,save,math
root=D/"test"

def paired_audit():
    x=pd.read_csv(root/"runs.csv")
    s=pd.read_csv(root/"seeds.csv")
    # Uncertainty pertains to the seed mean of within-seed median differences.
    # Six paired seeds -> enumerate the full empirical bootstrap distribution.
    draws=np.indices((6,)*6).reshape(6,-1)
    rows=[]
    for (g,r),sub in s.groupby(["group","rate"]):
        for metric in ["eff","miss","p99","tight_miss","tight99","goodput"]:
            z=sub.pivot(index="seed",columns="policy",values=metric)
            if z.isna().all().all():continue
            for candidate in ["v3","gate"]:
                if candidate not in z:continue
                diff=z.sub(z[candidate],axis=0)*(-1 if metric=="goodput" else 1)
                for other,v in diff.items():
                    if other==candidate:continue
                    means=v.values[draws].mean(axis=0)
                    rows.append([g,r,metric,candidate,other,v.mean(),*np.quantile(means,[.025,.975])])
    save(pd.DataFrame(rows,columns="group rate metric target other gain boot025 boot975".split()),root/"intervals.csv")
    u=pd.read_csv(root/"factorial.csv")
    rows=[]
    for (r,k),part in u.groupby(["rate","metric"]):
        for c in "split_auto split_dual auto_single auto_gate interaction split_effect auto_effect".split():
            v=part[c].values
            lo,hi=np.quantile(v[draws].mean(axis=0),[.025,.975])
            rows.append([r,k,c,v.mean(),lo,hi,(v>0).sum(),(v==0).sum()])
    save(pd.DataFrame(rows,columns="rate metric contrast gain boot025 boot975 wins ties".split()),root/"effect_intervals.csv")
    ranges=x.groupby(J)[["eff","p99","tight99","miss","host_total","pathmax"]]
    q=ranges.max()-ranges.min()
    save(q.reset_index(),root/"repeat_spans.csv")
    rows=[]
    for (g,p),z in x.groupby(["group","policy"]):
        t=s[(s.group==g)&(s.policy==p)]
        for criterion,passed in [
            ("all_repetitions",z.groupby("rate").pass99.all()),
            ("all_seed_medians",t.groupby("rate").pass99.min()==1),
            ("all_tight_medians",t.groupby("rate").tightpass.min()==1)]:
            if criterion=="all_tight_medians" and g=="P2":continue
            good=t[t.rate.isin(passed[passed].index)].groupby("rate").goodput.mean()
            rows.append([g,p,criterion,good.index.max(),good.max()])
    save(pd.DataFrame(rows,columns="group policy criterion max_nominal best_goodput".split()),root/"capacity.csv")
    # Ranking sensitive to which pass is chosen.
    save(x.groupby(["group","rate","policy","rep"])[["eff","tight_miss","miss","p99","tight99","goodput","host_total"]].mean().reset_index(),root/"by_rep.csv")
    save(x.nlargest(20,"hostmax")[K+["host_total","hostmax","pathmax","p99","miss","eff"]],root/"host_tails.csv")

def decisions():
    read=lambda f:pd.read_csv(root/(f+".csv.gz"),low_memory=False)
    b=read("batches")
    a=read("requests")
    key=K+["bid"]
    a=a[a.id>=100].copy()
    a["miss"]=(a.end-a.arrival)>a.slo
    a["upgrade"]=(a.model!="little")
    t=a.groupby(key).agg(misses=("miss","sum"),upgrades=("upgrade","sum"),count=("miss","size"))
    b=b.merge(t,on=key,validate="1:1")
    d=b.merge(read("decisions"),on=key,validate="1:1")
    d["actual"]=d.finish-d.tick
    d["error"]=d.actual-d.pred
    d["safe"]=d.pred+d["tail"]-d.host
    d["over"]=d.actual>d.slack
    d["optimistic50"]=(d.pred<=d.slack)&d.over
    d["optimistic95"]=(d.feasible==1)&d.over
    d["tail_exceed"]=d.actual>d.safe
    d["spill_us"]=np.maximum(0.,d.actual-d.next_us).where(d.next_us>0)
    d["spill_heavy"]=d.spill_us.where(d.upgrades>0)
    d["late_before"]=d.slack<0
    d["miss_infeasible"]=d.misses.where(d.feasible==0,0)
    d["miss_upgrade"]=d.misses.where(d.upgrades>0,0)
    d["miss_feasible"]=d.misses.where(d.feasible==1,0)
    d["mixed"]=d.combo.str.len()>1
    d["pair"]=d.plan=="pair"
    d["under_pressure"]=d["pressure"]==1
    assert not d.loc[d.under_pressure,"upgrades"].any()
    q=d.groupby(L).agg(n=("n","size"),conflicts=("conflict","sum"),splits=("pair","sum"),
          misses=("misses","sum"),before=("late_before","sum"),miss_infeasible=("miss_infeasible","sum"),
          miss_upgrade=("miss_upgrade","sum"),miss_feasible=("miss_feasible","sum"),high=("pressure","sum"),bypassed=("bypass","sum"),
          median_error=("error","median"),error95=("error",lambda x:x.quantile(.95)),
          optimistic50=("optimistic50","sum"),optimistic95=("optimistic95","sum"),tail_exceed=("tail_exceed","mean"),
          infeasible=("feasible",lambda x:(x==0).sum()),over=("over","sum"),
          spill_us=("spill_us","mean"),spill_upgrade_us=("spill_heavy","mean"))
    save(q.reset_index(),root/"safety.csv")
    save(d.groupby(L+["pressure","bypass"]).agg(batches=("n","size"),requests=("count","sum"),misses=("misses","sum"),
        upgrades=("upgrades","sum"),splits=("pair","sum")).reset_index(),root/"fallback.csv")
    # Leave trace, repeat and ID intact in the source. Rates below use all repeated trials.
    q=a[a.slo==2000].groupby(L).agg(n=("id","size"),tight_misses=("miss","sum"))
    save(q.reset_index(),root/"tight_counts.csv")
    b["b4"]=b.n>=4
    b["b8"]=b.n>=8
    b["bucket"]=b.plan=="bucket"
    b["bucket_requests"]=b.bucket*b["count"]
    save(b.groupby(L).agg(batch_n=("n","size"),b4=("b4","mean"),b8=("b8","mean"),bucket=("bucket","mean"),
        bucket_requests=("bucket_requests","sum"),requests=("count","sum")).reset_index(),root/"exposure.csv")
    for f in ("lut","fresh"):
        u=pd.read_csv(D/(f+"_parity.csv"))
        assert np.isfinite(u[["rel_l2","mae","max_abs"]]).all().all()
    l=pd.read_csv(D/"lno.csv.gz")
    save(l[l["sample"]%2==1].groupby("ds")[["k1","k2","k3","k4"]].mean().reset_index(),D/"lno_steps.csv")
if __name__=="__main__":
    paired_audit()
    decisions()
