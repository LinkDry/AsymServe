"""Paired precision audit, independent from queue policy and utility estimation."""
from base import *
from core import window
import copy

def run():
    priority()
    rand=random.Random(3617)
    models={s:m for s,m in v2models().items() if s in SIZES}
    items={}
    for c,d in zip(SH,DS):
        z=torch.load(V2/d/"X_test.pt",map_location="cpu",weights_only=True).cuda()
        task="fre" if z.size(2)==4 else "temporal"
        x,y=split(z,task,.25)
        items[c]=x[:256].cpu(),y[:256].cpu(),(z.shape,task)
    banks={}
    for name,dtype in (("fp16",torch.float16),("bf16",torch.bfloat16)):
        banks[name]=Bank({c:(x.to(dtype).pin_memory(),y,meta) for c,(x,y,meta) in items.items()},
                         {s:copy.deepcopy(m).to(dtype) for s,m in models.items()})
    rows=[];timing=[];splits=[]
    for s in SIZES:
        ref={}
        for c,(x,y,meta) in items.items():
            for name,p,inp in [("fp32",Serving(models[s],*meta,.25,True),x)]+[(n,b.paths[s,c],b.items[c][0]) for n,b in banks.items()]:
                out=torch.cat([p(z) for z in inp.cuda().split(1)]).float().cpu()
                ref[c,name]=out
                rows.extend([s,name,"one",1,c,i,v,0.] for i,v in enumerate(window(out,y).tolist()))
        for comb,b in [("AR",8),("ACBR",8),("ACBR",16),("AC",2),("CB",4)]:
            n=b//len(comb)
            cases=[]
            for name,bank in banks.items():
                outs=[torch.empty_like(items[c][1],dtype=bank.items[c][0].dtype,pin_memory=True) for c in comb]
                plan=bank.build(s,comb,(n,)*len(comb),"bucket")
                cases.append((name,bank,outs,plan))
            for r in range(-8,256//n):
                rand.shuffle(cases)
                j=max(0,r)*n
                for name,bank,outs,plan in cases:
                    src=[bank.items[c][0][j:j+n] for c in comb]
                    dst=[out[j:j+n] for out in outs]
                    start=clock()
                    launch(plan,src,dst,bank.lanes)
                    bank.lanes[0].synchronize()
                    if r>=0:timing.append([s,name,comb,b,r,(clock()-start)/1000])
            for name,bank,outs,_ in cases:
                for c,out in zip(comb,outs):
                    delta=(out.float()-ref[c,name]).abs().flatten(1).amax(1)
                    val=window(out,items[c][1])
                    assert torch.isfinite(val).all()
                    rows.extend([s,name,comb,b,c,i,v,ma] for i,(v,ma) in enumerate(zip(val.tolist(),delta.tolist())))
            print(s,comb,b,flush=True)
    bank=banks["fp16"]
    for high in ("small","base"):
        for a,c in itertools.product(SH,repeat=2):
            units=[bank.one("little",a,1,0),bank.one(high,c,1,1)]
            src=[bank.items[a][0][:1],bank.items[c][0][1:2]]
            dst=[torch.empty_like(items[u][1][:1],dtype=BF,pin_memory=True) for u in (a,c)]
            for r in range(-6,40):
                start=clock()
                launch(units,src,dst,bank.lanes)
                torch.cuda.synchronize()
                if r>=0:splits.append([a,c,high,r,(clock()-start)/1000])
            for h,t,y in zip(src,["little",high],dst):
                key=a if t=="little" else c
                torch.testing.assert_close(bank.paths[t,key](h.cuda()).cpu(),y,atol=0,rtol=0)
    save(pd.DataFrame(rows,columns="model dtype combo batch shape sample nmse max_abs".split()),"precision.csv.gz")
    save(pd.DataFrame(timing,columns="model dtype combo batch rep us".split()),"precision_time.csv")
    save(pd.DataFrame(splits,columns="fast slow upgrade rep us".split()),"split_time.csv")
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        run()
