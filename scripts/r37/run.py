"""Run new independent traces in randomly permuted blocks, with exclusive files per pass."""
from runtime import *
import platform,psutil,subprocess
ORDER=7377
def profiles(g,r):
    if g.startswith("P2"):
        ps=["v4","noShed","dual","pad","shape","edfShed","guard"]
        if g=="P2U" and r in (4000,5000,6000):ps+=["noDual","noPad","noShape"]
        if r>=4000:ps.append("sloOnly")
        return ps
    ps=["v4","noShed","edfLittle","edfShed","guard","little","fifoShed"]
    if g=="B2" and r in (4000,6000):ps+=["dual","pad","shape"]
    if r>=3000:ps.append("sloOnly")
    return ps

def jobs(mode):
    rng=random.Random(ORDER)
    tasks=[]
    for rep in range(3 if mode=="test" else 1):
        if mode=="test":
            blocks=[(g,r,s,profiles(g,r)) for g in RATES for r in RATES[g] for s in TEST]
        else:
            blocks=[(g,r,s,["noShed","expired","p50","p60","p90"]) for s in TUNE for g,r in
                    [("B1",2600),("B1",3200),("B1",4000),("B2",3000),("B2",4000),("B2",6000),
                     ("P2U",4000),("P2U",5000),("P2M",4000)]]
        rng.shuffle(blocks)
        for g,r,s,ps in blocks:
            rng.shuffle(ps)
            tasks.extend((rep,g,r,s,p) for p in ps)
    return tasks

def manifest():
    paths=[Path("scripts/r37")/f for f in ("runtime.py","run.py","choose.py","metrics.py","line.txt")]
    paths+=[Path("scripts")/f for f in ("r36/base.py","r36/features.c","r3/engine.py","r3/service.py","r35/dispatch.py","r2/sweep.py","r2/core.py","r2/assets.py")]
    paths+=[Path("reports/03/protocol.csv")]+[OUT/f for f in ("selector.csv","host.csv","utility.csv","bins.csv","lno.csv.gz")]
    sha=lambda b:hashlib.sha256(b).hexdigest()
    return dict(primary="v4",config=CONFIG,shed=Path("scripts/r37/line.txt").read_text().strip(),development=TUNE,test=TEST,
        repetitions=3,order_seed=ORDER,n=N,drop=100,period_us=PERIOD,rates=RATES,jobs=len(jobs("test")),
        aggregation="per-seed median then seed mean, raw run SLO pass; charge every shed as violation and NMSE 1",
        order_digest=sha(json.dumps(jobs("test")).encode()),
        sha256_lf={p.as_posix():sha(p.read_bytes().replace(b"\r\n",b"\n")) for p in paths},
        dll=sha(Path("E:/Projects/AsymServe-assets/features16.dll").read_bytes()))

class Recorder:
    def __init__(self,f,header,rep):
        self.rep=rep
        self.writer=csv.writer(f)
        self.writer.writerow(("group rate seed policy rep "+header).split())
    def writerows(self,rows):
        self.writer.writerows([*r[:4],self.rep,*r[4:]] for r in rows)
    def writerow(self,row):
        self.writerows([row])

def main(mode):
    priority()
    gc.disable()
    dest=DEST/mode
    if mode=="test":
        frozen=manifest()
        assert json.dumps(frozen,indent=2)==(DEST/"frozen.json").read_text()
        assert not set(TEST)&set(TUNE)
    dest.mkdir(exist_ok=True)
    assert not (dest/"order.csv").exists()
    system=Server()
    tasks=jobs(mode)
    pd.DataFrame(tasks,columns="rep group rate seed policy".split()).to_csv(dest/"order.csv",index=False)
    print(len(tasks),"trajectories",flush=True)
    for rep,block in itertools.groupby(tasks,key=lambda x:x[0]):
        with ExitStack() as stack:
            w=[]
            for name,h in zip(("requests","batches","mem","decisions","drops"),(
                "id ds sample slo arrival assigned admission bid model end window k1 k2 k3 k4",
                "bid model plan combo n pending scheduler lookup_ns stage sent launched finish",
                "allocated reserved free total","bid tick rate_hat bypass host pred slack feasible tail sustained pressure",
                "id next_bid depth tick deadline budget returned")):
                f=stack.enter_context(gzip.open(dest/(name+str(rep)+".csv.gz"),"xt",newline="",compresslevel=2))
                w.append(Recorder(f,h,rep))
            for _,*job in block:
                p=job[-1]
                if p=="guard":system.run(*job,w)
                else:system.live(*job,w,frozen["shed"] if mode=="test" else ("p50" if p=="noShed" else p))
        print("completed pass",rep,flush=True)
    print("done",mode,flush=True)

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="freeze":
        with (DEST/"frozen.json").open("x") as f:json.dump(manifest(),f,indent=2)
        print(manifest()["jobs"])
    else:
        assert mode in ("dev","test")
        d=dict(platform=platform.platform(),python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,
               pandas=pd.__version__,psutil=psutil.__version__,device=torch.cuda.get_device_name(),
               driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"]).decode().strip())
        (DEST/(mode+"_machine.json")).write_text(json.dumps(d,indent=2))
        with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
            main(mode)
