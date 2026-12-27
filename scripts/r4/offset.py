"""Post-primary ZF control. One quartet per occupied slot, paired ready offsets."""
from bench import *
import bench
def spec():
    verify()
    jobs=[]
    gen=random.Random(10910)
    for rate in [1200,2400]:
        for seed in [11011,11012,11013]:
            x=[[g,rate,seed,0,p] for g in ("Z0","Z3") for p in ("noShed","edfLittle","guard","whole")]
            gen.shuffle(x)
            jobs+=x
    return dict(mode="offset",seeds=3,jobs=jobs,files={p.name:sha(p) for p in [S/"offset.py",S/"bench.py",S/"plan.py",S/"zf.py"]})
def start():
    m=spec()
    assert json.loads((D/"offset.json").read_text())==m
    r.priority();gc.disable()
    s=Run()
    s.init_extra("zf")
    q=D/"offset"
    q.mkdir()
    work=m["jobs"]
    pd.DataFrame(work,columns="group rate seed rep policy".split()).rename_axis("job").to_csv(q/"order.csv")
    with ExitStack() as st:
        def make(n,h):
            return Writer(st.enter_context(gzip.open(q/(n+".csv.gz"),"wt",newline="",compresslevel=2)),h)
        s.times=make("clock","start_ns stop_ns n end_us last_arrival_us").w
        s.zw=make("quartets","id k valid se perfect").w
        raw=[make("gain"+str(i),"id perfect "+" ".join(t+str(j) for t in ["s","d"] for j in range(256))).w for i in range(3)]
        wr=[make(n+"0",h) for n,h in zip(["requests","batches","mem","decisions","drops"],[
            "id ds sample slo arrival assigned admission bid model end window k1 k2 k3 k4",
            "bid model plan combo n pending scheduler lookup_ns stage sent launched finish",
            "allocated reserved free total","bid tick rate_hat bypass host pred slack feasible tail sustained pressure",
            "id next_bid depth tick deadline budget returned"])]
        for j,(g,rate,seed,rep,p) in enumerate(work):
            s.job=j
            s.raw=raw[seed-11011]
            for w in wr:w.job=j
            s.prep(g,rate,seed,rep,p)
            times=1000*np.random.default_rng(seed+1_000_000).geometric(rate/4000,250).cumsum()
            a=np.repeat(times,4)+np.tile([0,100,200,300] if g=="Z3" else [0]*4,250)
            s.inputs=(a.tolist(),*s.inputs[1:])
            if p in ("guard","whole"):s.run(g,rate,seed,p,wr)
            else:s.live(g,rate,seed,p,wr,"p50")
    print("COMPLETE offset")
if __name__=="__main__":
    if "freeze" in sys.argv:
        with (D/"offset.json").open("x") as f:json.dump(spec(),f,indent=1)
    else:
        with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):start()
