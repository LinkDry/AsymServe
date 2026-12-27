"""Mixed precision and split-kernel probes independent of load tests."""
from prep import *
from core import window
import copy

def packed(dtype):
    items={}
    for c,d in zip(SH,DS):
        z=torch.load(V2/d/"X_test.pt",map_location="cpu",weights_only=True).cuda()
        task="fre" if z.size(2)==4 else "temporal"
        x,y=split(z,task,.25)
        items[c]=(x[:256].to(dtype).cpu().pin_memory(),y[:256].cpu(),(z.shape,task))
    return items

def measure():
    models={s:m for s,m in v2models().items() if s in SIZES}
    rows=[];timing=[]; splits=[]
    random.seed(1711)
    for dtype,name in [(torch.float32,"fp32"),(torch.bfloat16,"bf16"),(torch.float16,"fp16")]:
        items=packed(dtype)
        bank=Bank(items,{s:copy.deepcopy(m).to(dtype) for s,m in models.items()})
        for s in SIZES:
            ref={}
            for c,(x,y,meta) in items.items():
                p=bank.paths[s,c]
                pred=torch.cat([p(z) for z in x.cuda().split(1)]).float().cpu()
                ref[c]=pred
                val=window(pred,y)
                rows.extend([s,name,"one",1,c,i,v,0.,0.] for i,v in enumerate(val.tolist()))
            if dtype==torch.float32:continue
            for comb,b in [("AR",8),("ACBR",8),("ACBR",16)]:
                n=b//len(comb)
                outs=[torch.empty_like(items[c][1],dtype=dtype,pin_memory=True) for c in comb]
                plan=bank.build(s,comb,(n,)*len(comb),"bucket")
                for r in range(-6,256//n):
                    j=max(0,r)*n
                    src=[items[c][0][j:j+n] for c in comb]
                    dst=[out[j:j+n] for out in outs]
                    t=clock()
                    launch(plan,src,dst,bank.lanes)
                    bank.lanes[0].synchronize()
                    if r>=0:timing.append([s,name,comb,b,r,(clock()-t)/1000])
                for c,out in zip(comb,outs):
                    delta=(out.float()-ref[c]).abs().flatten(1)
                    val=window(out,items[c][1])
                    assert torch.isfinite(val).all()
                    rows.extend([s,name,comb,b,c,i,v,ma,me] for i,(v,ma,me) in enumerate(zip(
                        val.tolist(),delta.max(1).values.tolist(),delta.mean(1).tolist())))
            print(name,s,flush=True)
        if dtype==BF:
            # Explicit two-stream split for a pair, heavy example on lane 1.
            for high in ("small","base"):
                for a,c in itertools.product(SH,repeat=2):
                    units=[bank.one("little",a,1,0),bank.one(high,c,1,1)]
                    src=[items[a][0][:1],items[c][0][1:2]]
                    dst=[torch.empty_like(items[u][1][:1],dtype=BF,pin_memory=True) for u in (a,c)]
                    for r in range(-6,40):
                        start=clock()
                        launch(units,src,dst,bank.lanes)
                        torch.cuda.synchronize()
                        if r>=0:splits.append([a,c,high,r,(clock()-start)/1000])
                    for h,t,y in zip(src,["little",high],dst):
                        key=a if t=="little" else c
                        torch.testing.assert_close(bank.paths[t,key](h.cuda()).cpu(),y,atol=0,rtol=0)
        del bank
    save(pd.DataFrame(rows,columns="model dtype combo batch shape sample nmse max_abs mae".split()),"precision.csv.gz")
    save(pd.DataFrame(timing,columns="model dtype combo batch rep us".split()),"precision_time.csv")
    save(pd.DataFrame(splits,columns="fast slow upgrade rep us".split()),"split_time.csv")

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        measure()
