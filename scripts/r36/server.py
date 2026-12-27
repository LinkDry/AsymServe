"""Single deadline queue with a causal load guard and slot-specific spill cost."""
from base import *
import bisect
import service as old
import gc,gzip
from contextlib import ExitStack
sys.path.append(str(Path(__file__).resolve().parents[1]/"r35"))
from dispatch import choose_batch,group_host
N=old.N
SH=engine.SH
SIZES=engine.SIZES
OLD=("little","guard","whole","pool")
TUNE=(6360,6361,6362,6363)
TEST=(8611,8612,8613,8614,8615,8616)
PERIOD={"B1":0,"B2":1000,"P2":2000}
RATES={"B1":[1200,2000,2600,3200],"B2":[2000,3000,4000,6000],"P2":[4000]}
CONFIG={"beta":.062,"lookback":4000,"history":80000,"min_history":16000,
        "high_async":2650,"high_sync":3450,"instant_async":2750,"instant_sync":4250,
        "wait_async":325,"queue":4,"wait":450,"strict_max":4,"negative":-.01,"positive":.05,"tail":"p95"}

def workload(group,rate,seed):
    rng=np.random.default_rng(seed)
    z=rng.exponential(1e6/rate,N).cumsum()
    q,r=np.divmod(z,40000)
    y=q*40000+np.where(r<10000,r/.5,20000+(r-10000)/1.5)
    period=PERIOD[group]
    if period:y=np.ceil(y/period)*period
    ds=rng.choice(len(DS),N,p=[.10,.30,.20,.10,.20,.10])
    tight=rng.random(N)<.30
    if group=="P2":tight[:]=False
    ids=np.zeros(N,dtype=int)
    for j,d in enumerate(DS):
        end=1667 if j in (0,5) else 2000
        ids[ds==j]=rng.choice(np.arange(int(seed in TEST),end,2),sum(ds==j),replace=False)
    return y.tolist(),ds.tolist(),ids.tolist(),np.where(tight,2000,5000).tolist()

old.trace=workload

class Server(old.System):
    def __init__(self,mode):
        models={s:m.to(BF) for s,m in v2models().items() if s in SIZES}
        self.full=[data(ds) for ds in DS]
        self.bank=Bank(dict(zip(SH,self.full)),models)
        self.inp=[list(x.view(torch.int16).numpy()) for x,_,_ in self.full]
        lib=ctypes.CDLL("E:/Projects/AsymServe-assets/features16.dll")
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
            for combo,counts,_ in old.SPECS:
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
                        for head,i in zip(SH,(a,b,c,d)):
                            if i:old.pack(head,a,b,c,d)
        self.eager={}
        for j,(x,y,_) in enumerate(self.full):
            for s in SIZES:
                p=self.bank.paths[s,CODE[j]]
                self.eager[j,s]=torch.cat([p(v.cuda()) for v in x[:16].split(1)]).cpu().float()
        self.config=CONFIG
        self.pred={}
        df=pd.read_csv(OUT/"utility.csv")
        for c,(_,_,(size,task)) in zip(SH,self.full):
            d=df[(df.task==task)&(df.H==size[3])&(df.W==size[4])]
            arr=[d[d.model==s].sort_values("bin")[["window","k1","k2","k3","k4"]].values.tolist() for s in SIZES]
            self.pred[c]=list(zip(*arr))
        lat=pd.read_csv(OUT/"selector.csv")
        self.prices={(r.size,r.combo,tuple(map(int,r.counts.split("-"))),r.plan):r.cal for r in lat.itertuples()}
        self.split=pd.read_csv(OUT/"split_time.csv").groupby(["fast","slow","upgrade"]).us.median().to_dict()
        self.adjust={}

        self.default=(60.,160.)
        if mode!="cost":
            tab=pd.read_csv(OUT/"host.csv")
            self.adjust={(r.n,r.shapes,r.features):(r.p50,getattr(r,CONFIG["tail"])) for r in tab.itertuples()}
        for combo,counts,_ in old.SPECS:
            if len(combo)==1:continue
            for m in SIZES:
                k=(m,combo,counts)
                if (k,"pad") not in self.plans:
                    self.plans[k,"pad"]=self.bank.build(*k,"pad")
        self.warm()
        self.meta=pd.read_csv(Path("reports/03/protocol.csv")).drop_duplicates("ds").set_index("ds")
        self.steps=[float(self.meta.loc[d,"dt_ms"])*1000 if self.full[j][2][1]=="temporal" else 0. for j,d in enumerate(DS)]
        assert self.steps==[v*1000 for v in old.DT]
        print("Ready",len(self.plans),torch.cuda.memory_reserved(),self.default,flush=True)

    def forecast(self,j,i,c):
        self.measure(*self.args[j][i])
        t,f,_,_=self.bins[c]
        k=9*bisect.bisect_left(t,self.value[0])+bisect.bisect_left(f,self.value[1])
        return self.pred[c][k]

    def decide(self,observations,actions,split,rate,rest,beta,margin,next_us,slot):
        # Each observation holds a frame-calibrated error vector per model,
        # already waited time, sampling interval, and remaining effective slack.
        limit=min(v[3] for v in observations)-margin
        def cost(t,models):
            future=rate*slot*max(0.,t-next_us) if slot else rate*t*t/2
            harm=beta*(rest*t+future)/500.
            for (scores,wait,dt,_),m in zip(observations,models):
                step=min(4,max(1,math.ceil((wait+t)/dt))) if dt else 0
                harm+=scores[m][step]
            return harm
        best=math.inf
        choice=0
        feasible=False
        for m,t in enumerate(actions):
            if t>limit: continue
            val=cost(t,[m]*len(observations))
            if val<best:best,choice,feasible=val,m,True
        test=0
        improvement=0.
        if feasible and split:
            gains=[u[0][0]-u[2][0] for u,_,_,_ in observations]
            if min(gains)<self.config["negative"] and max(gains)>self.config["positive"]:
                test=1
                for alt,(t,models) in enumerate(split,3):
                    if models[gains.index(min(gains))] or t>limit:continue
                    val=cost(t,models)
                    if val<best:
                        improvement+=best-val
                        best,choice=val,alt
        return choice,feasible,test,improvement

    def live(self,group,rate,seed,policy,wr):
        arrival,ds,ids,slo=workload(group,rate,seed)
        codes=[CODE[j] for j in ds]
        steps=[self.steps[j] for j in ds]
        entries=[(t+min(v,dt*4 or v),t+v,i) for i,(t,v,dt) in enumerate(zip(arrival,slo,steps))]
        x=[self.inp[j][i] for j,i in zip(ds,ids)]
        admit=[0.]*N
        end=[0.]*N
        marks=[None]*N
        positions={c:[] for c in SH}
        batches=[]
        detail=[]
        q=[]
        incoming=done=left=0
        cfg=self.config

        force="dual" if policy=="gateDual" else (policy if policy in ("dual","pad") else None)
        gate=policy in ("gate","gateDual")
        beta=cfg["beta"]
        period=PERIOD[group]
        slot=0 if policy=="continuous" else period
        high=cfg["high_sync" if period else "high_async"]
        instant=cfg["instant_sync" if period else "instant_async"]
        wait_cap=cfg["wait"] if period else cfg["wait_async"]
        long_left=0
        start=clock()
        def now():return (clock()-start)*.001
        def receive(t):
            nonlocal incoming
            while incoming<N and arrival[incoming]<=t:
                tic=clock()
                bisect.insort_right(q,entries[incoming])
                admit[incoming]=(clock()-tic)*.001
                incoming+=1
        while done<N:
            if not q:
                while now()<arrival[incoming]:pass
            receive(now())
            tic=clock()
            nowus=(tic-start)*.001
            depth=len(q)
            while left<incoming and arrival[left]<nowus-cfg["lookback"]:left+=1
            lam=(incoming-left)/cfg["lookback"]

            while long_left<incoming and arrival[long_left]<nowus-cfg["history"]:long_left+=1
            sustained=(incoming-long_left)*1e6/min(cfg["history"],max(cfg["min_history"],nowus))
            pressure=sustained>=high
            next_us=period-nowus%period if period else 0.
            combo,counts,take=choose_batch(q,codes,policy=="shape",depth<=cfg["strict_max"])
            n=len(take)
            for i in take:q.remove(entries[i])
            age=nowus-min(arrival[i] for i in take)
            slack=min(entries[i][0] for i in take)-nowus
            bypass=(policy=="edfLittle" or pressure or depth>=cfg["queue"] or
                    lam*1e6>=instant or age>=wait_cap)
            host,tail=self.adjust.get(group_host(n,len(combo),not bypass),self.default)
            margin=tail-host
            idx=0;test=0;improvement=0.
            k=("little",combo,counts)
            tl=clock()
            tag=force if force and len(combo)>1 else self.lut[k]
            lookup=clock()-tl
            duration=self.prices[*k,tag]+host
            feasible=duration+margin<=slack
            if not bypass:
                obs=[(self.forecast(ds[i],ids[i],codes[i]),nowus-arrival[i],steps[i],entries[i][0]-nowus) for i in take]
                paths=[force if force and len(combo)>1 else self.lut[m,combo,counts] for m in SIZES]
                actions=[self.prices[m,combo,counts,t]+host for m,t in zip(SIZES,paths)]
                split=[]
                if gate and n==2:
                    for i in (0,1):
                        for h in (1,2):
                            tm=self.split[codes[take[i]],codes[take[1-i]],SIZES[h]]+host
                            split.append((tm,[0,h] if i==0 else [h,0]))
                idx,feasible,test,improvement=self.decide(obs,actions,split,lam,len(q),beta,margin,next_us,slot)
                if idx<3:duration,tag=actions[idx],paths[idx]
            if idx<3:
                s=SIZES[idx]
                units=self.plans[(s,combo,counts),tag]
                rows=[(s,c,[i for i in take if codes[i]==c]) for c in combo]
            else:
                duration,pair=split[idx-3]
                s,tag="mixed","pair"
                rows=[(SIZES[pair[h]],codes[take[h]],[take[h]]) for h in sorted((0,1),key=pair.__getitem__)]
                units=[self.bank.single[m,c,1,l] for l,(m,c,_) in enumerate(rows)]
            schedule=(clock()-tic)*.001
            bidx=len(batches)
            t0=clock()
            src=[];dst=[]
            offsets={}
            for m,c,idxs in rows:
                l=len(idxs)
                off=offsets.get(c,0)
                h=self.host[c][off:off+l]
                offsets[c]=off+l
                view=self.views[c]
                for o,i in enumerate(idxs):view[off+o]=x[i]
                src.append(h)
                k=len(positions[c])
                dst.append(self.out[c][k:k+l])
                positions[c].extend(idxs)
                for i in idxs:marks[i]=(bidx,m)
            staging=(clock()-t0)*.001
            sent=now()
            launch(units,src,dst,self.lanes)
            dual=tag in ("dual","pair")
            self.events[0].record(self.lanes[0])
            if dual:self.events[1].record(self.lanes[1])
            launched=now()
            while not self.events[0].query() or (dual and not self.events[1].query()):
                if incoming<N and now()>=arrival[incoming]:receive(now())
            finished=now()
            for i in take:end[i]=finished
            batches.append((bidx,s,tag,combo,n,depth,schedule,lookup,staging,sent,launched,finished))
            detail.append((bidx,nowus,lam*1e6,int(bypass),host,duration,slack,int(feasible),test,improvement,tail,sustained,int(pressure),next_us))
            done+=n
        err=np.full((N,5),np.nan)
        for c,indices in positions.items():
            if not indices:continue
            y=torch.stack([self.full[ds[i]][1][ids[i]] for i in indices])
            diff=self.out[c][:len(indices)].float()-y
            a=diff.square().sum((1,3,4))
            b=y.square().sum((1,3,4))
            err[indices,0]=(a.sum(1)/b.sum(1)).numpy()
            if steps[indices[0]]:err[indices,1:]=(a/b).numpy()
        assert np.isfinite(err[:,0]).all()
        key=[group,rate,seed,policy]
        wr[0].writerows([*key,i,ds[i],ids[i],slo[i],round(arrival[i],4),None,admit[i],*marks[i],round(end[i],4),
                         *[format(v,".7g") for v in err[i]]] for i in range(N))
        wr[1].writerows([*key,*row] for row in batches)
        wr[2].writerow([*key,torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),*torch.cuda.mem_get_info()])
        wr[3].writerows([*key,*row] for row in detail)
        print(*key,len(batches),round(np.percentile(np.subtract(end,arrival)[100:],99)),flush=True)
        gc.collect()
