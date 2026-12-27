"""Re-measure routed shapes in an independent process on disjoint input rows."""
from engine import *
import pandas as pd
from calibrate import save

def run():
    torch.set_num_threads(1)
    random.seed(888)
    batches=pd.read_csv(OUT/"batches.csv.gz")
    use=batches[(batches.policy=="asym") & (batches.combo.str.len()>1)]
    live=use.groupby(["model","combo","n"]).size().rename("visits").reset_index().rename(columns={"model":"size","n":"batch"})
    models={s:m.to(BF) for s,m in v2models().items() if s in SIZES}
    items={}
    for c,ds in zip(SH,DS):
        x,y,z=data(ds)
        items[c]=x[101:165:2].contiguous(),y[101:165:2],z
    bank=Bank(items,models)
    keys=["size","combo","batch"]
    table=pd.read_csv(OUT/"selector.csv").query("selected and shapes>1 and batch<=16").copy()
    table=table.merge(live,how="left",on=keys).fillna({"visits":0})
    with (OUT/"fresh.csv").open("w",newline="") as f,(OUT/"fresh_parity.csv").open("w",newline="") as h,(OUT/"fresh_mem.csv").open("w",newline="") as m:
        writers=[csv.writer(v) for v in (f,h,m)]
        for a,b in zip(writers,["plan rep i us","plan shape elements max_abs mae rel_l2","allocated reserved free"]):
            a.writerow(("size combo batch counts "+b).split())
        for s in SIZES:
            targets=table[table["size"]==s].sample(frac=1,random_state=58)
            for row in targets.itertuples():
                bench(bank,s,row.combo,tuple(map(int,row.counts.split("-"))),writers)
            bank.single.clear()
            torch.cuda.empty_cache()
    t=pd.read_csv(OUT/"fresh.csv").groupby(keys+["plan"]).us.median().unstack().reset_index()
    t=t.merge(table,on=keys)
    tags=["pad","dual","serial","bucket"]
    t["best"]=t[tags].idxmin(axis=1)
    t["best_us"]=t[tags].min(axis=1)
    t["picked_us"]=[r[r.plan] for _,r in t.iterrows()]
    t["loss"]=100*(t.picked_us/t.best_us-1)
    save(t,"generalization")
    print(len(t),t.visits.sum(),(t.loss==0).mean(),np.average(t.loss==0,weights=t.visits),np.average(t.loss,weights=t.visits))
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        run()
