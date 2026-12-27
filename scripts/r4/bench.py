"""Instrument the frozen r37/r3 methods. No added dispatch work on Default."""
import sys,inspect,textwrap,gzip,csv,platform,subprocess,os
from contextlib import ExitStack
from plan import *
sys.path.insert(0,str(S.parent/"r37"))
import runtime as r
from runtime import np,pd,torch,clock,old,gc
import zf
original=r.workload
def adapt(fn,env,edits):
    src=textwrap.dedent(inspect.getsource(fn))
    for a,b in edits:
        assert src.count(a)==1,a
        src=src.replace(a,b)
    scope={}
    exec(compile(src,"<r4_"+fn.__name__+">","exec"),env,scope)
    return scope[fn.__name__]
common=[("start=clock()","self.arm()\n    start=clock()"),
        ("err=np.full","self.after(start,positions,ids,arrival,end,marks)\n    err=np.full")]
class Run(r.Server):
    live=adapt(r.Server.live,vars(r),common+[
        ('policy=="noDual"','policy in ("noDual","fifoDual","edfDual")'),
        ('fifo=policy in ("little","fifoShed")','fifo=policy in ("little","fifoShed","fifoDual")'),
        ('("edfLittle","edfShed")','("edfLittle","edfShed","edfDual")'),
        ('"noPad","noShape")','"noPad","noShape","fifoDual","edfDual","blind","noShadow")')])
    run=adapt(old.System.run,vars(old),common)
    def arm(self):
        if self.sensor:self.sensor.arm(self.job,self.rep)
    def after(self,start,pos,ids,arr,end,marks):
        stop=clock()
        if self.sensor:self.sensor.finish(self.job,start,stop)
        self.times.writerow([self.job,start,stop,len(ids),max(end),max(arr)])
        if self.mode=="zf":zf.emit(self,pos,ids,arr,end,marks)
    def plain(self,*args):return self.flat
    def init_extra(self,mode):
        self.mode=mode
        self.sensor=None
        if mode in ("power","contend"):
            from sensor import Sensor
            self.sensor=Sensor(mode)
        tab=pd.read_csv(r.OUT/"utility.csv")
        self.flat=[np.average(tab[tab.model==m][["window","k1","k2","k3","k4"]],weights=tab[tab.model==m].n,axis=0).tolist() for m in r.SIZES]
        if mode=="trace":self.trace=pd.read_csv(D/"profile.csv.gz")
    def prep(self,g,rate,s,rep,p):
        self.config=dict(r.CONFIG)
        if p=="noShadow":self.config["beta"]=0.
        self.forecast=self.plain if p=="blind" else super().forecast
        self.rep=rep
        rng=np.random.default_rng(s)
        if self.mode in ("matrix","fill","smoke"):
            r.N=1000
            r.TEST=tuple(set(r.TEST)|{s})
            self.inputs=original(g,rate,s)
        elif self.mode=="zf":
            r.PERIOD[g]=1000
            ids=rng.permutation(np.arange(1,2000,2)).tolist()
            # Poisson number of intact quartets on 1 ms boundaries
            a=np.repeat(np.ceil(rng.exponential(4e6/rate,250).cumsum()/1000)*1000,4)
            self.inputs=(a.tolist(),[1]*1000,ids,[2000]*1000)
        else:
            if self.mode=="trace":
                q=self.trace
                step=r.PERIOD[g]=int(g[-1])*1000
                a=q.us.values
                if step:a=np.ceil(a/step)*step
                u=q["u"+str(s)].values
                ds=np.searchsorted([.1,.4,.6,.7,.9,1],rng.random(len(a))).astype(int)
                mask=(ds==1)|(ds==4)
                ds[mask]=np.where(rng.random(mask.sum())<.25+.7*u[mask],1,4)
            else:
                n=rate*(5 if self.mode=="power" else 1)
                t=rng.exponential(1e6/rate,n).cumsum()
                q,b=np.divmod(t,40000)
                a=q*40000+np.where(b<10000,b/.5,20000+(b-10000)/1.5)
                step=r.PERIOD[g]
                if step:a=np.ceil(a/step)*step
                ds=rng.choice(6,n,p=[.1,.3,.2,.1,.2,.1])
            ids=2*rng.integers(0,np.where((ds==0)|(ds==5),833,1000))+1
            self.inputs=(a.tolist(),ds.tolist(),ids.tolist(),np.where(rng.random(len(a))<.3,2000,5000).tolist())
        r.N=old.N=len(self.inputs[0])
        old.trace=r.workload=lambda *_:self.inputs
        for c in r.SH:
            n=sum(r.CODE[j]==c for j in self.inputs[1])
            if n>len(self.out[c]):
                self.out[c]=torch.empty((n,*self.out[c].shape[1:]),pin_memory=True,dtype=r.BF)
                self.out[c].zero_()
        gc.collect()
class Writer:
    def __init__(self,f,h):
        self.w=csv.writer(f);self.w.writerow(["job",*h.split()])
    def writerows(self,seq):
        self.w.writerows([self.job,*x[4:]] for x in seq)
    def writerow(self,row):self.writerows([row])
def main(mode):
    r.priority();gc.disable()
    work=order(mode)
    dest=D/mode if mode!="smoke" else A/"smoke"
    if mode!="smoke":
        assert json.loads((D/(mode+".json")).read_text())==manifest(mode)
    dest.mkdir(exist_ok=True)
    assert mode=="smoke" or not (dest/"order.csv").exists()
    server=Run()
    server.init_extra(mode)
    pd.DataFrame(work,columns="group rate seed rep policy".split()).rename_axis("job").to_csv(dest/"order.csv")
    print(mode,len(work),flush=True)
    with ExitStack() as st:
        def make(n,h):
            f=st.enter_context(gzip.open(dest/(n+".csv.gz"),"wt",newline="",compresslevel=2))
            return Writer(f,h)
        server.times=make("clock","start_ns stop_ns n end_us last_arrival_us").w
        if mode=="zf":
            server.zw=make("quartets","id k valid se perfect").w
            raw=[make("gain"+str(i),"id perfect "+" ".join(t+str(j) for t in ["s","d"] for j in range(256))).w for i in range(4)]
        for job,(g,rate,s,rep,p) in enumerate(work):
            step=100 if mode in ('matrix','fill','zf') else 10
            if job%step==0:
                part=str(job//step)
                if job:shard.close()
                shard=st.enter_context(ExitStack())
                wr=[]
                for name,h in zip(["requests","batches","mem","decisions","drops"],[
                    "id ds sample slo arrival assigned admission bid model end window k1 k2 k3 k4",
                    "bid model plan combo n pending scheduler lookup_ns stage sent launched finish",
                    "allocated reserved free total","bid tick rate_hat bypass host pred slack feasible tail sustained pressure",
                    "id next_bid depth tick deadline budget returned"]):
                    f=shard.enter_context(gzip.open(dest/(name+part+".csv.gz"),"wt",newline="",compresslevel=2))
                    wr.append(Writer(f,h))
            for w in wr:w.job=job
            server.job=job
            if mode=="zf":server.raw=raw[s-10511]
            server.prep(g,rate,s,rep,p)
            if p in ("guard","whole","pool","base"):server.run(g,rate,s,p,wr)
            else:server.live(g,rate,s,p,wr,"p50")
        if server.sensor:server.sensor.close()
    print("COMPLETE",mode,flush=True)
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main(sys.argv[1])
