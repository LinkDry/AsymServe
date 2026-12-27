"""Unified deadline queue. Timing predictions use residual host measurements."""
from prep import *
import service as old
import bisect, json, gzip, gc, hashlib
from contextlib import ExitStack

N=old.N
OLD=("little","small","whole","guard","pool","asym")
TUNE=(535,536)
TEST=(7511,7512,7513,7514,7515)
RATES={"B1":[1200,2000,2600,3200],"B2":[2000,3000,4000,6000,8000]}
CONFIG={"beta":.057,"lookback":4000,"bypass_rate":.00325,"bypass_queue":4,"bypass_wait":500,
        "strict_max":4,"negative":-.01,"positive":.05}
def workload(group,rate,seed):
    rng=np.random.default_rng(seed)
    z=rng.exponential(1e6/rate,N).cumsum()
    q,r=np.divmod(z,40000)
    y=q*40000+np.where(r<10000,r/.5,20000+(r-10000)/1.5)
    if group=="B2": y=np.ceil(y/1000)*1000
    ds=rng.choice(len(DS),N,p=[.10,.30,.20,.10,.20,.10])
    tight=rng.random(N)<.30
    ids=np.zeros(N,dtype=int)
    for j,d in enumerate(DS):
        k=sum(ds==j)
        end=1667 if j in (0,5) else 2000
        ids[ds==j]=rng.choice(np.arange(int(seed in TEST),end,2),k,replace=False)
    return y.tolist(),ds.tolist(),ids.tolist(),np.where(tight,2000,5000).tolist()

old.trace=workload
BIT={c:1<<(5*i) for i,c in enumerate(SH)}
EXACT={sum(BIT[c]*n for c,n in zip(combo,counts)):(combo,counts) for combo,counts,_ in old.SPECS}
def choose_batch(q,codes,only,strict):
    # Longest exact EDF prefix. At equal effective AND SLO deadlines, allow
    # exchangeable UE order to fill an exact template without dummy slots.
    if only:
        head=codes[q[0][2]]
        idx=[i for _,_,i in q[:16] if codes[i]==head]
        n=max(v for v in (1,2,4,8,12,16) if v<=len(idx))
        return head,(n,),idx[:n]
    # EDF anchor. Fill currently unused rows using earliest compatible UEs.
    # Do not displace the first effective deadline from a batch.
    if not strict:
        if len(q)==1:
            return codes[q[0][2]],(1,),[q[0][2]]
        slots={c:[] for c in SH}
        for _,_,i in q[:16]:slots[codes[i]].append(i)
        combo,counts=old.pack(codes[q[0][2]],*map(len,slots.values()))
        return combo,counts,[i for c,n in zip(combo,counts) for i in slots[c][:n]]
    code=0
    prefix=q[:16]
    for n,(_,_,i) in enumerate(prefix,1):
        code+=BIT[codes[i]]
        if code in EXACT:
            combo,counts=EXACT[code]
            end=n
    if end<len(prefix) and prefix[end-1][:2]==prefix[end][:2]:
        boundary=prefix[end][:2]
        avail=[z for z in prefix if z[:2]<=boundary]
        slots={c:[] for c in SH}
        for _,_,i in avail:slots[codes[i]].append(i)
        c2,n2=old.pack(codes[q[0][2]],*map(len,slots.values()))
        if sum(n2)>end:
            take=[i for c,n in zip(c2,n2) for i in slots[c][:n]]
            if all(i in take for d,e,i in prefix if (d,e)<boundary):
                return c2,n2,take
    return combo,counts,[i for _,_,i in prefix[:end]]

def group_host(n,shapes,features):
    return (min(n,5),min(shapes,3),int(features))

class Server(old.System):
    def __init__(self,mode):
        super().__init__()
        self.config=CONFIG
        self.pilot_strict=mode in ('cost','pilot')
        self.testing=mode=='test'
        self.pred={}
        df=pd.read_csv(DEST/"utility.csv")
        for c,(_,_,(size,task)) in zip(SH,self.full):
            d=df[(df.task==task)&(df.H==size[3])&(df.W==size[4])]
            arr=[d[d.model==s].sort_values("bin")[["window","k1","k2","k3","k4"]].values.tolist() for s in SIZES]
            self.pred[c]=list(zip(*arr))
        lat=pd.read_csv(OUT/"selector.csv")
        self.prices={(r.size,r.combo,tuple(map(int,r.counts.split("-"))),r.plan):r.cal for r in lat.itertuples()}
        self.split=pd.read_csv(DEST/"split_time.csv").groupby(["fast","slow","upgrade"]).us.median().to_dict()
        self.adjust={}
        rr=pd.read_csv(OUT/"batches.csv.gz").query('policy=="asym"')
        self.default=float((rr.scheduler+rr.stage+rr.launched-rr.sent).median())
        if mode!="cost":
            tab=pd.read_csv(DEST/"host.csv")
            self.adjust={(r.n,r.shapes,r.features):r.us for r in tab.itertuples()}
        for combo,counts,_ in old.SPECS:
            if len(combo)==1:continue
            for m in SIZES:
                k=(m,combo,counts)
                if (k,"pad") not in self.plans:
                    self.plans[k,"pad"]=self.bank.build(*k,"pad")
        self.warm()
        self.meta=pd.read_csv(OUT/"protocol.csv").drop_duplicates("ds").set_index("ds")
        self.steps=[float(self.meta.loc[d,"dt_ms"])*1000 if self.full[j][2][1]=="temporal" else 0. for j,d in enumerate(DS)]
        assert self.steps==[v*1000 for v in old.DT]
        print("Ready",len(self.plans),torch.cuda.memory_reserved(),self.default,flush=True)

    def forecast(self,j,i,c):
        self.measure(*self.args[j][i])
        t,f,_,_=self.bins[c]
        k=9*bisect.bisect_left(t,self.value[0])+bisect.bisect_left(f,self.value[1])
        return self.pred[c][k]

    def decide(self,observations,actions,split,rate,rest,beta):
        # Each observation holds a frame-calibrated error vector per model,
        # already waited time, sampling interval, and remaining effective slack.
        limit=min(v[3] for v in observations)
        def cost(t,models):
            harm=beta*(rest*t+rate*t*t/2)/500.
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
        force=policy if policy in ("dual","pad") else None
        gate=policy=="gate"
        beta=0 if policy=="noShadow" else cfg["beta"]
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
            combo,counts,take=choose_batch(q,codes,policy=="shape",self.pilot_strict or policy=="strict" or
                                           (self.testing and depth<=cfg["strict_max"]))
            n=len(take)
            for i in take:q.remove(entries[i])
            age=nowus-min(arrival[i] for i in take)
            slack=min(entries[i][0] for i in take)-nowus
            bypass=(depth>=cfg["bypass_queue"] or lam>=cfg["bypass_rate"] or age>=cfg["bypass_wait"])
            if policy=="edfLittle":bypass=True
            elif policy=="noBypass":bypass=False
            host=self.adjust.get(group_host(n,len(combo),not bypass),self.default)
            idx=0;test=0;improvement=0.
            k=("little",combo,counts)
            tl=clock()
            tag=force if force and len(combo)>1 else self.lut[k]
            lookup=clock()-tl
            duration=self.prices[*k,tag]+host
            feasible=duration<=slack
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
                idx,feasible,test,improvement=self.decide(obs,actions,split,lam,len(q),beta)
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
            detail.append((bidx,nowus,lam*1e6,int(bypass),host,duration,slack,int(feasible),test,improvement))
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
