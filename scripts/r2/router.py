"""A fixed-budget router sanity check on held-out WiFo-2 D19. No scheduler."""
import time,csv,random
import numpy as np
import torch
from assets import V2,OUT
from core import BS,BF,timing,graph,window
from sweep import v2models,Serving,split,features

def main():
    torch.set_num_threads(4)
    models=v2models()
    z=torch.load(V2/"D19/X_test.pt",weights_only=True).cuda()
    with (OUT/"feature_time.csv").open("w",newline="") as ft,(OUT/"pool.csv").open("w",newline="") as fr:
        wt,wr=csv.writer(ft),csv.writer(fr)
        wt.writerow(["task","batch","i","us"])
        wr.writerow(["task","batch","plan","i","us","window_nmse","first","last"])
        for task in ("fre","temporal"):
            obs,target=split(z,task,.25)
            # Odd IDs only, independently shuffled. Pick the feature on even IDs.
            import pandas as pd
            table=pd.read_csv(OUT/"v2_gaps.csv")
            c=table.query('ds=="D19" and mask==0.25 and source=="small" and target=="base" and task==@task').iloc[0]
            fid=["time_diff","freq_diff","power_cv","power"].index(c.feature)
            sign=float(c.sign)
            ids=np.random.default_rng(344).permutation(np.arange(1,len(z),2))
            h=obs[ids].to(BF).cpu().pin_memory()
            target=target[ids]
            small,base=(Serving(models[s].to(BF),z.shape,task,.25,True) for s in ["small","base"])
            for b in BS:
                wt.writerows([task,b,i,t] for i,t in enumerate(timing(lambda x:features(x.float()),h[:b],300)))
                if b==1: continue
                k=b//4
                inputs=h[:b].cuda()
                def pool(x):
                    order=(sign*features(x.float())[:,fid]).argsort(descending=True)
                    y=torch.cat((base(x[order[:k]]),small(x[order[k:]])))
                    return torch.empty_like(y).index_copy_(0,order,y)
                def random_slot(x):
                    return torch.cat((base(x[:k]),small(x[k:])))
                plans={name:graph(lambda:fn(inputs)) for name,fn in
                       [("small",small),("base",base),("random",random_slot),("route",pool)]}
                sync=torch.cuda.current_stream().synchronize
                results={tag:torch.empty((len(h)//b*b,*y.shape[1:]),dtype=BF,pin_memory=True)
                         for tag,(g,y) in plans.items()}
                def step(i,tag):
                    g,y=plans[tag]
                    start=time.perf_counter_ns()
                    inputs.copy_(h[i:i+b],non_blocking=True)
                    g.replay()
                    results[tag][i:i+b].copy_(y,non_blocking=True)
                    sync()
                    return (time.perf_counter_ns()-start)/1e3
                tags=list(plans)
                for tag in tags:
                    for _ in range(10): step(0,tag)
                times={t:[] for t in tags}
                rng=random.Random(57)
                for i in range(0,len(h)-b+1,b):
                    rng.shuffle(tags)
                    for tag in tags: times[tag].append(step(i,tag))
                for tag,buf in results.items():
                    pred=buf.cuda()
                    t=target[:len(buf)]
                    losses=[window(pred,t)]
                    if task=="temporal":
                        losses+=[window(pred[:,:,j],t[:,:,j]) for j in (0,-1)]
                    else:
                        losses+=[torch.full_like(losses[0],float("nan"))]*2
                    mat=torch.stack(losses,1).view(-1,b,3).mean(1).tolist()
                    wr.writerows([task,b,tag,i,v,*line] for i,(v,line) in enumerate(zip(times[tag],mat)))
                    print(task,b,tag,np.median(times[tag]),float(losses[0].mean()),flush=True)
                fr.flush()
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
