"""WiFo-2 Dense graph templates. Shape codes ordered longest first."""
import sys, itertools, random, csv, time, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"r2"))
from sweep import Serving,v2models,split
from core import BF,torch,np
from assets import V2
from torch.nn import functional as F
OUT=Path("reports/03")
clock=time.perf_counter_ns
SIZES=("little","small","base")
DS=["Argos_43","D19","D17","RM_070703","D18","Argos_56"]
# Each letter has a distinct input/output geometry. D19/D18 share one graph.
CODE="ACBRCA"
SH="ACBR"
def data(ds):
    z=torch.load(V2/ds/"X_test.pt",map_location="cpu",weights_only=True)
    task="fre" if ds.startswith("Argos") else "temporal"
    x,t=split(z.cuda(),task,.25)
    return x.to(BF).cpu(),t.cpu(),(z.shape,task)

def templates():
    for k in range(1,5):
        for combo in itertools.combinations(SH,k):
            totals={1:[1,2,4,8,12,16,24,32],2:[2,4,8,12,16,24,32],3:[3,4,6,8,12,16,24,32],4:[4,8,12,16,24,32]}[k]
            for total in totals:
                yield "".join(combo),tuple(total//k+int(i<total%k) for i in range(k))

def blocks(ls,x):
    for layer in ls: x=layer(x)
    return x

def mixed(paths,counts,kind):
    m=paths[0].m
    def stack(ls,lens):
        top=max(lens)
        lengths=[n for n,b in zip(lens,counts) for _ in range(b)]
        mask=(torch.arange(top,device="cuda")[None,:] <
              torch.tensor(lengths,device="cuda")[:,None])[:,None,None,:]
        totals=[b*l for b,l in zip(counts,lens)]
        def run(parts):
            pad=kind=="pad"
            if pad:
                x=torch.cat([F.pad(a,(0,0,0,top-n)) for a,n in zip(parts,lens)],0)
            else:
                x=torch.cat([a.flatten(0,1) for a in parts],0)
            def separate(y):
                return [z.view(b,n,*y.shape[1:]) for z,n,b in zip(y.split(totals),lens,counts)]
            for layer in ls:
                a=layer.attn
                heads=a.num_heads if hasattr(a,"num_heads") else a.heads
                z=layer.norm1(x)
                q,k,v=[proj(z).unflatten(-1,(heads,-1)) for proj in (a.q,a.k,a.v)]
                if pad:
                    out=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                                                      attn_mask=mask).transpose(1,2)
                else:
                    out=torch.cat([F.scaled_dot_product_attention(qi.transpose(1,2),ki.transpose(1,2),
                            vi.transpose(1,2)).transpose(1,2).flatten(0,1)
                            for qi,ki,vi in zip(separate(q),separate(k),separate(v))])
                x=x+a.proj(out.flatten(-2))
                x=x+layer.mlp(layer.norm2(x))
            if pad: return [z[:,:n] for z,n in zip(x.split(counts),lens)]
            return separate(x)
        return run
    enc=stack(m.blocks,[p.k for p in paths])
    dec=stack(m.decoder_blocks,[p.n for p in paths])
    def run(*inputs):
        parts=enc([p.embed(x)+p.enc for x,p in zip(inputs,paths)])
        parts=dec([p.restore(m.decoder_embed(m.norm(z)))+p.dec for z,p in zip(parts,paths)])
        return tuple(p.readout(m.decoder_norm(z)) for p,z in zip(paths,parts))
    return run

def capture(fn,x,stream):
    with torch.cuda.stream(stream):
        ref=fn(*x)
        g=torch.cuda.CUDAGraph()
        g.capture_begin()
        y=fn(*x)
        g.capture_end()
        g.replay()
        for a,b in zip(y,ref):
            assert torch.equal(a,b)
    return g,y

class Bank:
    def __init__(self,items,models):
        self.items=items
        self.lanes=[torch.cuda.current_stream(),torch.cuda.Stream()]
        self.single={}
        self.paths={(s,c):Serving(models[s],*items[c][2],.25,True) for c in SH for s in SIZES}
        self.refs={}
    def one(self,s,c,n,lane):
        key=s,c,n,lane
        if key not in self.single:
            p=self.paths[s,c]
            x=self.items[c][0][:n].cuda()
            torch.cuda.synchronize()
            g,y=capture(lambda t:(p(t),),[x],self.lanes[lane])
            self.single[key]=(g,x,y[0],lane)
        return self.single[key]

    def build(self,s,combo,counts,tag):
        if tag in ("dual","serial","one"):
            units=[self.one(s,c,n,i%2 if tag=="dual" else 0) for i,(c,n) in enumerate(zip(combo,counts))]
            return units
        xs=[self.items[c][0][:n].cuda() for c,n in zip(combo,counts)]
        fn=mixed([self.paths[s,c] for c in combo],counts,tag)
        g,y=capture(fn,xs,self.lanes[0])
        return [(g,xs,y,0,fn)]

def launch(units,src,dst,lanes):
    if len(units[0])==5:
        g,xs,ys,_,_=units[0]
        for x,h in zip(xs,src): x.copy_(h,non_blocking=True)
        g.replay()
        for d,y in zip(dst,ys): d.copy_(y,non_blocking=True)
    else:
        for (g,x,y,lane),h,d in zip(units,src,dst):
            if lane:
                with torch.cuda.stream(lanes[lane]):
                    x.copy_(h,non_blocking=True)
                    g.replay()
                    d.copy_(y,non_blocking=True)
            else:
                x.copy_(h,non_blocking=True)
                g.replay()
                d.copy_(y,non_blocking=True)

def bench(bank,s,combo,counts,w):
    src=[bank.items[c][0][:n].pin_memory() for c,n in zip(combo,counts)]
    for c,n in zip(combo,counts):
        if (s,c) not in bank.refs:
            p=bank.paths[s,c]
            bank.refs[s,c]=torch.cat([p(x) for x in bank.items[c][0][:32].cuda().split(1)]).cpu().float()
    ref=[bank.refs[s,c][:n] for c,n in zip(combo,counts)]
    dst=[torch.empty_like(r,dtype=BF,pin_memory=True) for r in ref]
    tags=["serial","dual","pad","bucket"] if len(combo)>1 else ["one"]
    plans={tag:bank.build(s,combo,counts,tag) for tag in tags}
    key=[s,combo,sum(counts),"-".join(map(str,counts))]
    def step(tag):
        start=clock()
        launch(plans[tag],src,dst,bank.lanes)
        if tag=="dual": torch.cuda.synchronize()
        else: bank.lanes[0].synchronize()
        return (clock()-start)*.001
    for tag in tags:
        print(key,tag,flush=True)
        for _ in range(5): step(tag)
        for c,d,r in zip(combo,dst,ref):
            diff=d.float()-r
            rel=float(diff.norm()/r.norm())
            assert rel<.12,(key,tag,c,rel)
            w[1].writerow([*key,tag,c,d.numel(),float(diff.abs().max()),float(diff.abs().mean()),rel])
    for rep in range(4):
        random.shuffle(tags)
        for tag in tags:
            for i in range(10):
                w[0].writerow([*key,tag,rep,i,step(tag)])
    w[2].writerow([*key,torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),torch.cuda.mem_get_info()[0]])

def main():
    torch.set_num_threads(1)
    random.seed(77)
    models={s:m.to(BF) for s,m in v2models().items() if s in SIZES}
    items={c:data(ds) for c,ds in zip(SH,DS)}
    bank=Bank(items,models)
    with (OUT/"lut.csv").open("w",newline="") as f,(OUT/"parity.csv").open("w",newline="") as h,(OUT/"mem.csv").open("w",newline="") as mem:
        w=[csv.writer(v) for v in (f,h,mem)]
        for a,b in zip(w,["plan rep i us","plan shape elements max_abs mae rel_l2","allocated reserved free"]):
            a.writerow(("size combo batch counts "+b).split())
        for s in SIZES:
            cases=list(templates())
            random.shuffle(cases)
            for j,(combo,counts) in enumerate(cases):
                if j%5==0:
                    print(s,j,len(cases),combo,counts,torch.cuda.memory_reserved()//2**20,flush=True)
                    f.flush()
                bench(bank,s,combo,counts,w)
            bank.single.clear()
            torch.cuda.empty_cache()

if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
