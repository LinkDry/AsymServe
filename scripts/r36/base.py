"""FP16 binding for the round 3 graph engine. No modifications to prior experiments."""
from pathlib import Path
import sys,ctypes
sys.path.append(str(Path(__file__).resolve().parents[1]/"r3"))
import engine
engine.OUT=Path("reports/03_6")
engine.BF=engine.torch.float16
from engine import *
import pandas as pd
import json,hashlib
def priority():
    import psutil
    proc=psutil.Process()
    proc.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
    print("priority",proc.nice(),flush=True)
    assert proc.nice()==psutil.ABOVE_NORMAL_PRIORITY_CLASS
    torch.set_num_threads(1)
def save(z,name):
    z.to_csv(OUT/name,index=False,float_format="%.10g",compression={"method":"gzip","mtime":0} if name.endswith(".gz") else None)

def sweep(fresh):
    priority()
    random.seed(317 if fresh else 316)
    models={s:m.half() for s,m in v2models().items() if s in SIZES}
    items={}
    start=256 if fresh else 0
    for c,d in zip(SH,DS):
        x,y,meta=data(d)
        items[c]=(x[start:start+64:2].contiguous(),y[start:start+64:2].contiguous(),meta)
    bank=Bank(items,models)
    name="fresh" if fresh else "lut"
    with (OUT/(name+".csv")).open("w",newline="") as f,(OUT/(name+"_parity.csv")).open("w",newline="") as h,(OUT/(name+"_mem.csv")).open("w",newline="") as mem:
        w=[csv.writer(v) for v in (f,h,mem)]
        for a,b in zip(w,["plan rep i us","plan shape elements max_abs mae rel_l2","allocated reserved free"]):
            a.writerow(("size combo batch counts "+b).split())
        for s in SIZES:
            cases=list(templates())
            random.shuffle(cases)
            for combo,counts in cases:
                bench(bank,s,combo,counts,w)
            bank.single.clear()
            torch.cuda.empty_cache()
    key=["size","combo","batch","counts"]
    t=pd.read_csv(OUT/(name+".csv")).groupby(key+["plan"]).us.median().rename("fresh" if fresh else "cal").reset_index()
    if not fresh:
        t["selected"]=t.groupby(key).cal.rank(method="first")==1
        save(t,"selector.csv")
    else:
        t=t.merge(pd.read_csv(OUT/"selector.csv"),on=key+["plan"],validate="1:1")
        t["oracle"]=t.groupby(key).fresh.transform("min")
        t["loss"]=100*(t.fresh/t.oracle-1)
        t["hit"]=t.loss==0
        save(t,"generalization.csv")
        print(t[t.selected & (t.combo.str.len()>1)].groupby(t.batch<=16).agg({"hit":["size","sum"],"loss":["mean","max"]}))
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        sweep("fresh" in sys.argv)
