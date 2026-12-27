from dispatch import *
import statistics
def jobs(mode):
    if mode=="cost":
        return [("B1",1200,535,"gate"),("B1",3200,535,"v2"),("B2",3000,535,"gate"),("B2",6000,535,"v2")]
    if mode=="fill":
        return [(g,r,536,p) for g in RATES for r in ([1200,2000,3200] if g=="B1" else [2000,3000,4000,6000])
                for p in ("v2","strict","gate","guard","little")]
    if mode=="pilot":
        return [(g,r,536,p) for g in RATES for r in ([1200,2000,3200] if g=="B1" else [2000,4000,6000]) for p in ("little","guard","v2","gate","noShadow")]
    assert mode=="test"
    out=[]
    for g,grid in RATES.items():
        for r in grid:
            profiles=[*OLD,"v2","gate","strict"]
            if g=="B2":profiles+=["dual","pad","shape"]
            if r in ([1200,2000,3200] if g=="B1" else [2000,4000]):
                profiles+=["noShadow","edfLittle","noBypass"]
            for p in profiles:
                for seed in TEST:out.append((g,r,seed,p))
    return out

def fit(root):
    keys=["group","rate","policy","seed","bid"]
    a=pd.read_csv(root/"batches.csv.gz").merge(pd.read_csv(root/"decisions.csv.gz"),on=keys)
    a["us"]=a.finish-a.tick-(a.pred-a.host)
    a["n"]=a.n.clip(upper=5)
    a["shapes"]=a.combo.str.len().clip(upper=3)
    a["features"]=1-a.bypass
    # Estimate dispatch-to-return residual. LUT already includes launch & copies.
    table=[]
    for n in range(1,6):
        for h in range(1,min(3,n)+1):
            for f in (0,1):
                z=a[(a.n==n)&(a.shapes==h)&(a.features==f)]
                if len(z)<12:z=a[(a.shapes==h)&(a.features==f)]
                if len(z)<12:z=a[a.shapes==h]
                table.append([n,h,f,len(z),z.us.quantile(.60),z.us.median(),z.us.quantile(.95)])
    save(pd.DataFrame(table,columns="n shapes features count us median p95".split()),"host.csv")
    print(pd.read_csv(DEST/"host.csv").round(2))

def main(mode):
    torch.set_num_threads(1)
    gc.disable()
    dest=DEST/mode
    dest.mkdir(exist_ok=True)
    if mode=="test":
        assert not (dest/"requests.csv.gz").exists()
        from lock import verify
        verify()
    system=Server(mode)
    tasks=jobs(mode)
    random.Random(877).shuffle(tasks)
    print(len(tasks),"trajectories",flush=True)
    with ExitStack() as stack:
        w=[]
        for name,h in zip(("requests","batches","mem","decisions"),(
            "id ds sample slo arrival assigned admission bid model end window k1 k2 k3 k4",
            "bid model plan combo n pending scheduler lookup_ns stage sent launched finish",
            "allocated reserved free total","bid tick rate_hat bypass host pred slack feasible conflict margin")):
            f=stack.enter_context(gzip.open(dest/(name+".csv.gz"),"wt",newline="",compresslevel=2))
            w.append(csv.writer(f))
            w[-1].writerow(("group rate seed policy "+h).split())
        for job in tasks:
            if mode=="pilot" and job[-1] in ("v2","gate","noShadow"):
                system.pilot_strict=True
            fn=system.run if job[-1] in OLD else system.live
            fn(*job,w)
    if mode=="cost":fit(dest)
    print("done",mode,flush=True)

if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main(sys.argv[1])
