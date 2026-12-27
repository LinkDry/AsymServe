"""Paced open-loop arrivals, asynchronous CUDA work and online CPU admission."""
from engine import *
from collections import deque
from bisect import bisect_left
import ctypes
import gc, gzip, json, platform, hashlib
import pandas as pd
from contextlib import ExitStack
from functools import lru_cache

N=1000
DT=[0,.5,.5,.5,1,0]
POLICIES=["little","small","base","whole","guard","pool","asym"]
VARIANTS=["dual","bucket","shape","blind","static"]
def trace(group,rate,seed):
    rng=np.random.default_rng(seed)
    # Piecewise constant intensity. Invert integrated intensity across a 40ms cycle.
    y=rng.exponential(1e6/rate,N).cumsum()
    if group=="B":
        q,r=np.divmod(y,40000)
        y=q*40000+np.where(r<10000,r/.5,20000+(r-10000)/1.5)
    ds=rng.choice(6,N,p=[.10,.30,.20,.10,.20,.10]) if group=="B" else np.ones(N,dtype=int)
    tight=rng.random(N)<.30 if group=="B" else np.zeros(N,dtype=bool)
    ids=np.zeros(N,dtype=int)
    for j in range(6):
        k=sum(ds==j)
        ids[ds==j]=rng.choice(np.arange(1,1667 if j in (0,5) else 2000,2),k,replace=False)
    return y.tolist(),ds.tolist(),ids.tolist(),np.where(tight,2000,5000 if group=="B" else 4000).tolist()

def rates(group):
    return [800,1600,2600,4000] if group=="A" else [600,1200,2000,3200,4800]

# Precompile an exact-count batch. Always include the oldest request's shape.
SPECS=[(c,b,tuple((q,n) for q,n in zip(c,b))) for c,b in templates() if sum(b)<=16]
SPECS.sort(key=lambda x:(sum(x[1]),len(x[0])),reverse=True)
@lru_cache(None)
def pack(old,nA,nC,nB,nR):
    cnt=dict(zip(SH,(nA,nC,nB,nR)))
    for c,b,pairs in SPECS:
        if old in c and all(cnt[q]>=n for q,n in pairs):
            return c,b

class System:
    def __init__(self):
        models={s:m.to(BF) for s,m in v2models().items() if s in SIZES}
        self.full=[data(ds) for ds in DS]
        self.bank=Bank(dict(zip(SH,self.full)),models)
        self.inp=[list(x.view(torch.int16).numpy()) for x,_,_ in self.full]
        lib=ctypes.CDLL("E:/Projects/AsymServe-assets/features.dll")
        self.measure=lib.measure
        self.measure.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_float)]
        self.measure.restype=None
        self.value=(ctypes.c_float*2)()
        self.args=[]
        for j,(x,_,_) in enumerate(self.full):
            assert x.is_contiguous() and x.shape[-1]%4==0 and x.shape[-1]>=8
            self.args.append([(a.ctypes.data,*x.shape[2:],self.value) for a in self.inp[j]])
            from sweep import features
            ref=features(x.float())[:,:2].numpy()
            out=[]
            for arg in self.args[-1]:
                self.measure(*arg)
                out.append(list(self.value))
            np.testing.assert_allclose(ref,out,rtol=2e-5,atol=2e-6)
            print("feature max diff",DS[j],np.abs(ref-out).max(),flush=True)
        self.host={c:torch.empty_like(self.full[i][0][:16],pin_memory=True) for i,c in enumerate(SH)}
        self.views={c:h.view(torch.int16).numpy() for c,h in self.host.items()}
        self.out={c:torch.empty_like(self.full[i][1][:N],dtype=BF,pin_memory=True) for i,c in enumerate(SH)}
        bins=pd.read_csv(OUT/"bins.csv")
        self.bins={}
        for c,(_,_,(size,task)) in zip(SH,self.full):
            d=bins[(bins.task==task)&(bins.H==size[3])&(bins.W==size[4])]
            self.bins[c]=(d.time_upper.tolist()[::9],d.freq_upper.tolist()[:9],d.gain.tolist(),d.ls.tolist())
        self.lut={}
        self.cost={}
        self.plans={}
        self.mem=[]
        t=pd.read_csv(OUT/"selector.csv")
        for row in t[t.selected & (t.batch<=16)].itertuples():
            key=(row.size,row.combo,tuple(map(int,row.counts.split("-"))))
            self.lut[key]=row.plan
            self.cost[key]=row.cal
        for s in SIZES:
            for c in SH:
                for b in [1,2,4,8,16]:
                    for lane in (0,1):self.bank.one(s,c,b,lane)
            for combo,counts,_ in SPECS:
                key=(s,combo,counts)
                for plan in sorted(set([self.lut[key]]+([] if len(combo)==1 else ["bucket","dual"]))):
                    self.plans[key,plan]=self.bank.build(*key,plan)
            torch.cuda.synchronize()
            self.mem.append([s,len(self.plans),torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),*torch.cuda.mem_get_info()])
            print("resident",self.mem[-1],flush=True)
        self.lanes=self.bank.lanes
        self.events=[torch.cuda.Event() for _ in self.lanes]
        # Populate finite batch templates, excluding arrival times and user labels.
        for a in range(17):
            for b in range(17-a):
                for c in range(17-a-b):
                    for d in range(17-a-b-c):
                        for old,i in zip(SH,(a,b,c,d)):
                            if i:pack(old,a,b,c,d)
        self.eager={}
        for j,(x,y,_) in enumerate(self.full):
            for s in SIZES:
                p=self.bank.paths[s,CODE[j]]
                self.eager[j,s]=torch.cat([p(v.cuda()) for v in x[:16].split(1)]).cpu().float()
        self.warm()
    def warm(self):
        for (key,tag),plan in self.plans.items():
            s,combo,counts=key
            src=[self.full[SH.index(c)][0][:n].pin_memory() for c,n in zip(combo,counts)]
            dst=[self.out[c][:n] for c,n in zip(combo,counts)]
            launch(plan,src,dst,self.lanes)
            torch.cuda.synchronize()
            for c,n,d in zip(combo,counts,dst):
                ref=self.eager[SH.index(c),s][:n]
                assert float((ref-d.float()).norm()/ref.norm())<.06
        for event,lane in zip(self.events,self.lanes):
            event.record(lane)
            event.synchronize()
    def classify(self,j,i):
        self.measure(*self.args[j][i])
        t,f,vals,ls=self.bins[CODE[j]]
        k=9*bisect_left(t,self.value[0])+bisect_left(f,self.value[1])
        return vals[k],ls[k]
    def run(self,group,rate,seed,policy,wr):
        arrival,ds,ids,slo=trace(group,rate,seed)
        codes=[CODE[j] for j in ds]
        deadlines=[t+min(v,DT[j]*4000 or v) for t,v,j in zip(arrival,slo,ds)]
        x=[self.inp[j][i] for j,i in zip(ds,ids)]
        route=policy not in (*SIZES,"whole","guard")
        splitpool=policy in ("pool","staticpool")
        tiered=route and not splitpool and policy!="hybrid"
        qs={s:deque() for s in SIZES} if tiered else {"fifo":deque()}
        assigned=[None]*N
        admit=[0.]*N
        end=[0.]*N
        marks=[None]*N
        positions={c:[] for c in SH}
        batches=[]
        incoming=done=backlog=0
        start=clock()
        def now():return (clock()-start)*.001
        def receive(t):
            nonlocal incoming,backlog
            while incoming<N and arrival[incoming]<=t:
                i=incoming
                tic=clock()
                if route:
                    gain,ls=self.classify(ds[i],ids[i]) if policy!="blind" else (.055,.04)
                    if ls<.015 and gain<.025: s="little"
                    elif gain>.05 and slo[i]>2000:s="base"
                    else:s="small"
                    if policy not in ("static","staticpool"):
                        if backlog>=2 or t-arrival[i]>550:s="little"
                        elif backlog>=1 and s=="base":s="small"
                    assigned[i]=s
                qs[assigned[i] if tiered else "fifo"].append(i)
                incoming+=1
                backlog+=1
                admit[i]=(clock()-tic)*.001
        while done<N:
            if not backlog:
                while now()<arrival[incoming]:pass
            receive(now())
            tic=clock()
            if tiered:
                s=min((v for v in SIZES if qs[v]),key=lambda v:deadlines[qs[v][0]])
                q=qs[s]
            else:
                q=qs["fifo"]
                s=policy
            head=q[0]
            pending=len(q)
            slots={c:[] for c in SH}
            if splitpool:
                take=[q.popleft() for _ in range(min(16,pending))]
                parts={}
                for i in take:
                    parts.setdefault((assigned[i],codes[i]),[]).append(i)
                pieces=[]
                for (m,c),indices in parts.items():
                    while indices:
                        n=1<<(len(indices).bit_length()-1)
                        pieces.append((m,c,indices[:n]))
                        indices=indices[n:]
                pieces.sort(key=lambda p:-self.cost[p[0],p[1],(len(p[2]),)])
                load=[0.,0.]
                units=[]
                rows=[]
                for m,c,idx in pieces:
                    lane=int(load[1]<load[0])
                    load[lane]+=self.cost[m,c,(len(idx),)]
                    units.append(self.bank.single[m,c,len(idx),lane])
                    rows.append((m,c,idx))
                tag="pool"
                combo="".join(c for m,c,idx in rows)
                lookup=0.
                s="mixed"
            else:
                for i in itertools.islice(q,16): slots[codes[i]].append(i)
                a,c,b,r=map(len,slots.values())
                if policy=="shape":
                    combo=codes[head]
                    counts=(max(n for n in (1,2,4,8,12,16) if n<=len(slots[combo])),)
                else:combo,counts=pack(codes[head],a,c,b,r)
                take=[i for c,n in zip(combo,counts) for i in slots[c][:n]]
                for i in sorted(take): q.remove(i)
                age=now()-arrival[head]
                if s=="hybrid":
                    # Keep one common queue. Use sample-specific quality only if isolated.
                    if backlog==1 and age<250: s=assigned[head]
                    elif backlog<=2 and age<450 and "A" not in combo:s="small"
                    else:s="little"
                elif s=="guard":
                    s="small" if backlog<=2 and age<450 else "little"
                elif s=="whole":
                    s="base" if backlog<=1 and age<250 else ("small" if backlog<=3 and age<650 else "little")
                elif tiered and policy!="static":
                    budget=min(deadlines[i] for i in take)-now()
                    if backlog>=4 or age>600:s="little"
                    while s!="little" and self.cost[s,combo,counts]+55>budget:
                        s="small" if s=="base" else "little"
                key=s,combo,counts
                t0=clock()
                tag=self.lut[key]
                lookup=clock()-t0
                if len(combo)>1 and policy in ("dual","bucket"):tag=policy
                units=self.plans[key,tag]
                rows=[(s,c,slots[c][:n]) for c,n in zip(combo,counts)]
            schedule=(clock()-tic)*.001
            bidx=len(batches)
            t0=clock()
            src=[];dst=[]
            offsets={}
            for m,c,idx in rows:
                n=len(idx)
                off=offsets.get(c,0)
                h=self.host[c][off:off+n]
                offsets[c]=off+n
                view=self.views[c]
                for o,i in enumerate(idx): view[off+o]=x[i]
                src.append(h)
                k=len(positions[c])
                dst.append(self.out[c][k:k+n])
                positions[c].extend(idx)
                for i in idx:marks[i]=(bidx,m)
            staging=(clock()-t0)*.001
            sent=now()
            launch(units,src,dst,self.lanes)
            dual=tag in ("dual","pool")
            self.events[0].record(self.lanes[0])
            if dual:self.events[1].record(self.lanes[1])
            launched=now()
            n=len(take)
            backlog-=n
            while not self.events[0].query() or (dual and not self.events[1].query()):
                if incoming<N and now()>=arrival[incoming]:receive(now())
            finished=now()
            for i in take:end[i]=finished
            batches.append((bidx,s,tag,combo,n,pending,schedule,lookup,staging,sent,launched,finished))
            done+=n
        # No scorer or target is accessed by the dispatch loop.
        err=np.full((N,5),np.nan)
        for c,indices in positions.items():
            if not indices:continue
            y=torch.stack([self.full[ds[i]][1][ids[i]] for i in indices])
            diff=self.out[c][:len(indices)].float()-y
            a=diff.square().sum((1,3,4))
            b=y.square().sum((1,3,4))
            err[indices,0]=(a.sum(1)/b.sum(1)).numpy()
            if c!="A":err[indices,1:]=(a/b).numpy()
        assert np.isfinite(err[:,0]).all()
        key=[group,rate,seed,policy]
        wr[0].writerows([*key,i,ds[i],ids[i],slo[i],round(arrival[i],4),assigned[i],admit[i],*marks[i],round(end[i],4),
                         *[format(v,".7g") for v in err[i]]] for i in range(N))
        wr[1].writerows([*key,*row] for row in batches)
        wr[2].writerow([*key,torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),*torch.cuda.mem_get_info()])
        lat=np.subtract(end,arrival)
        print(*key,len(batches),round(np.quantile(lat[100:],.99)),round(float((lat[100:]>slo[100:]).mean()),3),flush=True)
        gc.collect()

def main(mode):
    torch.set_num_threads(1)
    gc.disable()
    system=System()
    dest=OUT if mode!="pilot" else Path(".local")
    if mode=="extra":
        dest=OUT/"extra"
        dest.mkdir(exist_ok=True)
    pd.DataFrame(system.mem,columns=["size","plans","allocated","reserved","free","total"]).to_csv(dest/"resident.csv",index=False)
    jobs=[]
    for seed in ([90] if mode=="pilot" else [191,192,193]):
        for group in ["A","B"]:
            for rate in (rates(group) if mode!="pilot" else ([1600] if group=="A" else [1200,3200])):
                for policy in POLICIES+(VARIANTS if group=="B" else []):
                    jobs.append((group,rate,seed,policy))
    if mode=="extra":
        jobs=[("B",rate,seed,policy) for seed in (411,412,413) for rate in (1200,2000,3200)
              for policy in ("asym","pool","static","staticpool","hybrid","guard","little","whole")]
    random.Random(230).shuffle(jobs)
    with ExitStack() as stack:
        w=[]
        for name,h in zip(("requests","batches","live_mem"),(
            "id ds sample slo arrival assigned admission bid model end window k1 k2 k3 k4",
            "bid model plan combo n pending scheduler lookup_ns stage sent launched finish",
            "allocated reserved free total")):
            f=stack.enter_context(gzip.open(dest/(name+".csv.gz"),"wt",newline="",compresslevel=3))
            w.append(csv.writer(f))
            w[-1].writerow(("group rate seed policy "+h).split())
        for job in jobs:system.run(*job,w)
    print("done",len(jobs),flush=True)
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main(sys.argv[1])
