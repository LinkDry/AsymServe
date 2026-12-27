"""Post-test audit. Attribute wait by the model in service at arrival, without inferring causality."""
from analyze import K,D,save,pd,np
root=D/"test"
def audit():
    a=pd.read_csv(root/"requests.csv.gz")
    b=pd.read_csv(root/"batches.csv.gz")
    assert not b.duplicated(K+["bid"]).any()
    b["device_path"]=b.finish-b.sent
    b["control"]=b.scheduler+b.stage+b.launched-b.sent
    b["prev"]=b.groupby(K).finish.shift()
    b["span"]=b.finish-b.prev
    a["lat"]=a.end-a.arrival
    a["miss"]=a.lat>a.slo
    a["tight"]=a.slo==2000
    a["regular_lat"]=a.lat.where(~a.tight)
    a["tight_miss"]=a.miss.where(a.tight).astype(float)
    active=np.full(len(a),"idle_or_control",dtype=object)
    remaining=np.zeros(len(a))
    a["peak"]=(a.arrival%40000>=20000)
    batches={key:u for key,u in b.groupby(K)}
    for key,u in a.groupby(K):
        z=batches[key]
        arrival=u.arrival.values
        idx=np.searchsorted(z.sent.values,arrival,side="right")-1
        busy=(idx>=0)&(z.finish.values[idx]>arrival)
        active[u.index[busy]]=z.model.values[idx[busy]]
        remaining[u.index[busy]]=z.finish.values[idx[busy]]-arrival[busy]
    a["in_service"]=active
    a["residual_us"]=remaining
    a=a[a.id>=100]
    b=b.merge(a[K+["bid"]].drop_duplicates(),on=K+["bid"])
    q=lambda p:lambda x:x.quantile(p)
    u=b.groupby(K).agg(batches=("n","size"),control50=("control","median"),control99=("control",q(.99)),
         path50=("device_path","median"),path99=("device_path",q(.99)),pathmax=("device_path","max"),
         path_gt2ms=("device_path",lambda x:(x>2000).sum()),max_control=("control","max"))
    v=a.groupby(K).agg(regular99_us=("regular_lat",q(.99)),misses=("miss","sum"),tight_misses=("tight_miss","sum"))
    save(u.join(v).reset_index(),root/"tails.csv")
    w=a.groupby(K[:-1]+["in_service","peak"]).agg(n=("id","size"),tight=("tight","sum"),miss=("miss","sum"),
        tight_miss=("tight_miss","sum"),mean_remaining_us=("residual_us","mean"))
    save(w.reset_index(),root/"overlap.csv")
    l=pd.read_csv(D/"lno.csv.gz")
    save(l[l["sample"]%2==1].groupby("ds")[["k1","k2","k3","k4"]].mean().reset_index(),D/"lno_steps.csv")
    z=pd.read_csv(root/"seeds.csv")
    # Pair with each active control on common seeds, dropping one seed at a time.
    t=[]
    for (g,r),rows in z.groupby(["group","rate"]):
        x=rows.pivot(index="seed",columns="policy",values="eff")
        for target in ("gate","v2"):
            for p in x:
                if p==target:continue
                diff=x[p]-x[target]
                loo=(diff.sum()-diff)/(len(diff)-1)
                t.append([g,r,target,p,(diff>0).sum(),diff.mean(),diff.median(),loo.min(),loo.max()])
    save(pd.DataFrame(t,columns="group rate target opponent wins gain median_gain loo_min loo_max".split()),root/"sensitivity.csv")
if __name__=="__main__":audit()
