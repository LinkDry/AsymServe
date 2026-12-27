"""Read the raw artifacts independently of the scoring and plotting code."""
from plan import *
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from asset_audit import check_archive_hash
import numpy as np,pandas as pd,re
base=D/"derived"
def close(a,b,eps=1e-7):
    np.testing.assert_allclose(a,b,rtol=0 if eps==.00006 else eps,atol=eps,equal_nan=True)
def check(mode):
    q=D/mode
    w=json.loads((D/(mode+".json")).read_text())
    for file,h in w["files"].items():
        if file=="load.dll" and not (A/file).exists():continue
        path=next(p/file for p in (S,D,A) if (p/file).exists())
        check_archive_hash(path,sha(path),h)
    order=pd.read_csv(q/"order.csv")
    assert order.iloc[:,1:].values.tolist()==w["jobs"]
    if mode!="offset":assert w["jobs"]==globals()["order"](mode)
    runs=pd.read_csv(base/(mode+"_runs.csv")).set_index("job")
    t=pd.read_csv(q/"clock.csv.gz").set_index("job")
    assert len(order)==len(runs)==len(t)
    assert (t.start_ns.values[1:]>t.stop_ns.values[:-1]).all()
    assert ((t.stop_ns-t.start_ns)*.001>=t.end_us-1e-4).all()
    if mode in ("zf","offset"):se=pd.read_csv(q/"quartets.csv.gz")
    if mode=="trace":
        profile=pd.read_csv(D/"profile.csv.gz")
        series=pd.read_csv(base/"trace_series.csv")
    if mode=="power":
        power=pd.read_csv(q/"samples.csv")
        assert (power.limit_mw==180000).all() and (power.energy_mj.diff().dropna()>=0).all()
    if mode=="contend":
        bg=pd.read_csv(q/"bursts.csv")
        assert (bg.event_us>0).all()
    seen={};total=executed=0
    if mode=="fill":
        reference={}
        for i in range(3):
            for chunk in pd.read_csv(Path("reports/03_7/test")/f"requests{i}.csv.gz",
                    usecols="group rate seed policy arrival slo ds sample".split(),chunksize=100000):
                a=chunk[(chunk.policy=="noShed")&chunk.group.str.startswith("P2")]
                for key,l in a.groupby(["group","rate","seed"]):
                    sig=hashlib.sha256(l[["arrival","slo","sample","ds"]].values.tobytes()).hexdigest()
                    assert reference.setdefault(key,sig)==sig and len(l)==1000
    for fn in q.glob("requests*.csv.gz"):
        def load(key):return pd.read_csv(q/fn.name.replace("requests",key),low_memory=False,float_precision="round_trip")
        b=load("batches");d=load("drops");m=load("mem");c=load("decisions")
        for j,l in load("requests").groupby("job"):
            a=l.reset_index(drop=True)
            r=runs.loc[j]
            assert len(a)==t.loc[j,"n"]
            assert np.array_equal(a.id,np.arange(len(a))) and (a["sample"]%2==1).all()
            sig=hashlib.sha256(a[["arrival","slo","sample","ds"]].values.tobytes()).hexdigest()
            key=r.group,r.rate,r.seed
            assert seen.setdefault(key,sig)==sig
            if mode=="fill":assert reference[key]==sig
            if mode=="trace":
                arr=profile.us.to_numpy()
                step=int(r.group[-1])*1000
                if step:arr=np.ceil(arr/step)*step
                close(arr,a.arrival,.00006)
                f=series[series.job==j]
                assert len(f)==196
                for row in f.iloc[::15].itertuples():
                    rgt=a.arrival<1000*row.end_ms if row.end_ms<10000 else a.arrival<=10000000
                    delay=(a.end-a.arrival)[(a.arrival>=row.start_ms*1000)&rgt]
                    assert len(delay)==row.n
                    close(np.percentile(delay,99)/1000,row.p99)
            if r.group in ["B2","P2U","P2M","ZF"]:
                assert (a.arrival%(1000 if r.group in ("B2","ZF") else 2000)==0).all()
            if r.group=="P2U":assert a.slo.eq(5000).all()
            if r.group=="P2M":assert set(a.slo)=={2000,5000} and .2<(a.slo==2000).mean()<.4
            assert (a.end>=a.arrival).all()
            sh=a.model.eq("shed")
            assert sh.equals(a.bid.eq(-1))
            g=a[~sh]
            u=b[b.job==j].set_index("bid")
            assert u.n.sum()==len(g)
            assert g.groupby("bid").size().eq(u.n).all()
            close(g.end,u.finish.loc[g.bid],.00006)
            assert (g.arrival.values<=u.sent.loc[g.bid].values+.00006).all()
            assert np.isfinite(g.window).all() and a[sh].window.isna().all()
            assert len(m[m.job==j])==1
            if r.policy!="pool":assert (g.model.values==u.model.loc[g.bid].values).all()
            if r.policy in ["fifoDual","edfDual","noDual","noPad"]:
                assert (u[u.combo.str.len()>1].plan==("pad" if r.policy=="noPad" else "dual")).all()
            if r.policy=="noShape":assert (u.combo.str.len()==1).all()
            if r.policy in ["fifoDual","edfDual","little","edfLittle"]:assert g.model.eq("little").all()
            x=c[c.job==j].set_index("bid")
            if len(x):
                assert len(x)==len(u)
                assert (u.model[(x.feasible==0)|(x.bypass==1)]=="little").all()
            h=d[d.job==j]
            assert sorted(h.id)==a.id[sh].tolist()
            if len(h):
                assert r.policy in ("v4","sloOnly")
                assert (h.tick>h.deadline-h.budget).all()
                close(h.returned,a.end.loc[h.id],.00006)
                due=a.slo if r.policy=="sloOnly" else np.minimum(a.slo,np.take([5000,2000,2000,2000,4000,5000],a.ds))
                close(h.deadline,(a.arrival+due).loc[h.id],.00006)
            total+=len(a);executed+=len(g)
            if mode in ("matrix","fill","zf","offset"):a=a.iloc[100:]
            us=(a.end-a.arrival).values
            fail=(a.bid.values<0)|(us>a.slo.values)
            dt=np.take([0,500,500,500,1000,0],a.ds)
            frames=np.zeros(len(a),dtype=int)
            for i in range(4):frames+=(dt>0)&(us>i*dt)
            frames[(dt>0)&(us==0)]=1
            good=~fail&((dt==0)|(us<=dt*4))
            score=np.ones(len(a))
            for i,field in enumerate(["window","k1","k2","k3","k4"]):
                idx=(frames==i)&good
                score[idx]=a[field].values[idx]
            span=(a.end.max()-a.arrival.min())/1e6
            close([score.mean(),np.percentile(us,99)/1000,fail.mean(),good.sum()/span,(~fail).sum()/span],
                  [r.eff,r.p99,r.miss,r.valid_rps,r.goodput])
            assert good.sum()==r.valid_n and fail.sum()==r.miss_n and r.n==len(a)
            if mode=="power":
                lo,hi=t.loc[j,["start_ns","stop_ns"]]
                p=power[(power.ns>=lo)&(power.ns<=hi)]
                assert len(p)>300
                raw=np.diff(np.interp([lo,hi],power.ns,power.energy_mj))[0]
                close(r.counter_j*1000,raw)
                ticks=np.r_[lo,p.ns.to_numpy(),hi]
                watts=np.interp(ticks,power.ns,power.instant_mw)/1000
                joules=np.dot(np.diff(ticks)*1e-9,.5*(watts[1:]+watts[:-1]))
                close([r.j,r.watts],[joules,joules*1e9/(hi-lo)])
                if good.any():close([r.mj,r.valid_j],[joules*1000/good.sum(),good.sum()/joules])
            if mode=="contend":
                log=bg[bg.job==j]
                assert (len(log)>0)==(r.rep>0) and len(log)==r.bursts
                if len(log):
                    assert log.period.is_monotonic_increasing and log.period.is_unique
                    assert log.start_ns.min()>=t.loc[j,"start_ns"]-5e6
                    assert log.finish_ns.max()>=t.loc[j,"stop_ns"]-10e6
            if mode in ("zf","offset"):
                z=se[se.job==j].sort_values('id')
                assert np.all(a.ds==1)
                ar=a.arrival.values.reshape(-1,4)
                close(ar-ar[:,0,None],np.tile([0,100,200,300] if r.group=="Z3" else [0]*4,(225,1)))
                if mode=="offset":
                    sig=hashlib.sha256(a[["sample"]].values.tobytes()+ar[:,0].tobytes()).hexdigest()
                    assert seen.setdefault((r.rate,r.seed),sig)==sig
                steps=np.ceil((a.end.values.reshape(-1,4).max(axis=1)-ar[:,0])/500)
                close(z.k,steps)
                assert np.array_equal(z.valid,(steps<=4)&good.reshape(-1,4).all(1))
                assert (z.loc[z.valid==0,["se","perfect"]]==0).all().all()
                close(z.se.mean(),r.se)
                err=a[["k1","k2","k3","k4"]].to_numpy().reshape(-1,4,4)
                per=[v[:,int(k)-1].mean() if ok else 1. for v,k,ok in zip(err,steps,z.valid)]
                close(np.mean(per),r.common_nmse)
    if mode in ("zf","offset"):
        for i,seed in enumerate(sorted(runs.seed.unique())):
            raw=pd.read_csv(q/f"gain{i}.csv.gz")
            val=raw.values[:,3:].reshape(-1,2,64,4)
            calc=np.log2(1+val[:,0]/val[:,1]).sum(-1).mean(-1)
            z=se.set_index(["job","id"]).loc[list(zip(raw.job,raw.id))]
            assert len(z)==2*se[se.job.isin(runs.index[runs.seed==seed])].valid.sum()
            close(calc,np.where(raw.perfect,z.perfect,z.se),2e-6)
    fields=["group","rate","policy"]+(["rep"] if mode=="contend" else [])
    master=pd.read_csv(base/(mode+".csv")).set_index(fields).sort_index()
    cols=["eff","p99","miss","valid_rps","goodput"]+(["se"] if mode in ("zf","offset") else [])
    close(runs.groupby(fields)[cols].mean(),master[cols])
    assert total==t.n.sum()
    print(mode,"PASS",len(runs),"jobs",total,"arrivals",executed,"executed",int(runs.n.sum()),"scored",flush=True)
if __name__=="__main__":
    for mode in sys.argv[1:] or ["matrix","fill","zf","trace","contend","power","offset"]:check(mode)
