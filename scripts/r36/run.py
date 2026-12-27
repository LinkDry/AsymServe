"""Pre-registered blocked randomization. One policy run per block and repetition."""
from server import *
import subprocess,platform

def profiles(g,r):
    if g=="P2":return ("v3","dual","pad","shape")
    a=["v3","gate","edfLittle","little","guard"]
    if g=="B1":return a+["whole","pool"]
    a+=["dual","gateDual","continuous"]
    if r in (3000,6000):a+=["pad","shape","whole","pool"]
    return a

def jobs(mode):
    rng=random.Random(6369)
    tasks=[]
    for rep in range(3 if mode=="test" else 1):
        blocks=[]
        if mode=="test":
            blocks=[(g,r,s,list(profiles(g,r))) for g in RATES for r in RATES[g] for s in TEST]
        elif mode=="cost":
            blocks=[(g,r,s,["gate"]) for s in TUNE[:2] for g in RATES for r in RATES[g]]
        elif mode=="pilot":
            blocks=[(g,r,s,["v3","edfLittle","gate","guard"]) for s in TUNE[2:] for g,r in
                    [("B1",1200),("B1",2000),("B1",3200),("B2",3000),("B2",4000)]]
        rng.shuffle(blocks)
        for g,r,s,ps in blocks:
            rng.shuffle(ps)
            tasks.extend((rep,g,r,s,p) for p in ps)
    return tasks

def manifest():
    paths=[Path("scripts/r36")/f for f in ("server.py","run.py","base.py","features.c","tables.py","precision.py")]
    paths+=[Path("scripts")/f for f in ("r3/engine.py","r3/service.py","r35/dispatch.py","r2/sweep.py","r2/core.py","r2/assets.py")]
    paths+=[Path("reports/03/protocol.csv")]+[OUT/f for f in ("selector.csv","host.csv","utility.csv","bins.csv","split_time.csv")]
    sha=lambda b:hashlib.sha256(b).hexdigest()
    return dict(primary="v3",variant="gate",config=CONFIG,development=TUNE,test=TEST,
        repetitions=3,order_seed=6369,n=N,drop=100,period_us=PERIOD,rates=RATES,jobs=len(jobs("test")),
        aggregation="within-seed median, across-seed mean; include raw and all-run SLO pass",
        order_digest=sha(json.dumps(jobs("test")).encode()),
        sha256_lf={p.as_posix():sha(p.read_bytes().replace(b"\r\n",b"\n")) for p in paths},
        dll=sha(Path("E:/Projects/AsymServe-assets/features16.dll").read_bytes()))

def fit(root):
    keys=["group","rate","policy","seed","rep","bid"]
    a=pd.read_csv(root/"batches.csv.gz").merge(pd.read_csv(root/"decisions.csv.gz"),on=keys,validate="1:1")
    a["us"]=a.finish-a.tick-(a.pred-a.host)
    a["n"]=a.n.clip(upper=5)
    a["shapes"]=a.combo.str.len().clip(upper=3)
    a["features"]=1-a.bypass
    table=[]
    for n in range(1,6):
        for h in range(1,min(3,n)+1):
            for f in (0,1):
                z=a[(a.n==n)&(a.shapes==h)&(a.features==f)]
                direct=len(z)
                if len(z)<30:z=a[(a.shapes==h)&(a.features==f)]
                if len(z)<30:z=a[a.shapes==h]
                table.append([n,h,f,direct,len(z),*z.us.quantile([.5,.6,.9,.95]).values])
    t=pd.DataFrame(table,columns="n shapes features direct count p50 p60 p90 p95".split())
    assert not t.isna().any().any()
    save(t,"host.csv")
    print(t.round(2))

class Recorder:
    def __init__(self,f,header):
        self.writer=csv.writer(f)
        self.writer.writerow(("group rate seed policy rep "+header).split())
    def writerows(self,rows):
        self.writer.writerows([*r[:4],self.rep,*r[4:]] for r in rows)
    def writerow(self,row):
        self.writerows([row])

def main(mode):
    priority()
    gc.disable()
    dest=OUT/mode
    if mode=="test":
        assert json.dumps(manifest(),indent=2)==(OUT/"frozen.json").read_text()
        assert not set(TEST)&set(TUNE)
    dest.mkdir(exist_ok=True)
    assert not (dest/"requests.csv.gz").exists()
    system=Server(mode)
    tasks=jobs(mode)
    save(pd.DataFrame(tasks,columns="rep group rate seed policy".split()),mode+"/order.csv")
    print(len(tasks),"trajectories",flush=True)
    with ExitStack() as stack:
        w=[]
        for name,h in zip(("requests","batches","mem","decisions"),(
            "id ds sample slo arrival assigned admission bid model end window k1 k2 k3 k4",
            "bid model plan combo n pending scheduler lookup_ns stage sent launched finish",
            "allocated reserved free total","bid tick rate_hat bypass host pred slack feasible conflict margin tail sustained pressure next_us")):
            f=stack.enter_context(gzip.open(dest/(name+".csv.gz"),"xt",newline="",compresslevel=2))
            w.append(Recorder(f,h))
        for rep,*job in tasks:
            for writer in w:writer.rep=rep
            fn=system.run if job[-1] in OLD else system.live
            fn(*job,w)
    if mode=="cost":fit(dest)
    print("done",mode,flush=True)

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="freeze":
        with (OUT/"frozen.json").open("x") as f:json.dump(manifest(),f,indent=2)
        print(manifest()["jobs"])
    else:
        assert mode in ("cost","pilot","test")
        with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
            main(mode)
