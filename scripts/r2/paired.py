"""Paired host-to-host B=1 retest on all D17 inputs, random order per pair."""
import time
import csv
import numpy as np
import torch
from core import ASSET,OUT,load,prepare,make,noisy,samples,graph,Pathway,BF,window

def main():
    torch.set_num_threads(4)
    obs,y=samples("D17").cuda().chunk(2,2)
    host=noisy(obs).to(BF).cpu().pin_memory()
    net=prepare(load("small"),"full",True)
    net.blocks=net.blocks[:3]
    net.decoder_blocks=net.decoder_blocks[:2]
    net.load_state_dict(torch.load(ASSET/"r2_small_3_2_keep14.pth",weights_only=True))
    models=[make(load("tiny")),net.eval().to(BF)]
    runs=[]
    for m in models:
        x=host[:1].cuda()
        p=Pathway(m,(len(host),2,16,*host.shape[3:]))
        g,z=graph(lambda:p(x))
        buf=torch.empty_like(z,device="cpu",pin_memory=True)
        runs.append((g,x,z,buf,p,torch.empty_like(y,device="cpu",dtype=BF)))
    sync=torch.cuda.current_stream().synchronize
    order=np.random.default_rng(917).integers(2,size=len(host))
    lat=np.empty((len(host),2))
    for j in range(-100,len(host)):
        src=host[j%len(host):j%len(host)+1]
        for k in (order[j],1-order[j]):
            g,x,z,buf,p,result=runs[k]
            t=time.perf_counter_ns()
            x.copy_(src,non_blocking=True)
            g.replay()
            buf.copy_(z,non_blocking=True)
            sync()
            lat[j,k]=(time.perf_counter_ns()-t)/1000
            result[j].copy_(buf[0])
    a,b=[window(r[-1].cuda(),y).cpu().numpy() for r in runs]
    with (OUT/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id","keep14_first","tiny_us","keep14_us","tiny_nmse","keep14_nmse"])
        w.writerows(zip(range(len(a)),order,*lat.T,a,b))
    print(np.percentile(lat,[50,95,99],axis=0),a.mean(),b.mean())

if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
