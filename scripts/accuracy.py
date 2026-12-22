"""Official evaluation, temporal round-trip and horizon-resolved NMSE."""
import copy
import csv
import torch
from common import load, prepare, samples, unpack, Pathway, DT, OUT, MODES, TYPES

def nmse(pred, target):
    return (pred-target).abs().square().flatten(1).sum(1) / target.abs().square().flatten(1).sum(1)

def official(m, z):
    losses, deltas = [], []
    torch.manual_seed(2026)
    p = Pathway(m,z.shape)
    for batch in z.split(16):
        x = batch.cuda()
        if not losses:
            state = torch.cuda.get_rng_state()
        _,_,y,t,mask = m(list(x.unsqueeze(1)),.5,"temporal")
        assert mask[:,:p.n//2].sum()==0 and mask[:,p.n//2:].min()==1
        losses.append(nmse(y[:,p.n//2:],t[:,p.n//2:]))
        if not deltas:
            torch.cuda.set_rng_state(state)
            noisy = x + torch.randn_like(x)*(x.square().mean()*.01).sqrt()
            restored = unpack(torch.cat([t.real,t.imag],2),p.h,p.w)
            torch.testing.assert_close(restored,noisy,rtol=0,atol=0)
            ref = unpack(torch.cat([y.real,y.imag],2),p.h,p.w)[:,:,x.size(2)//2:]
            val = p(noisy[:,:,:x.size(2)//2].contiguous())
            deltas.append((ref-val).abs().max().item())
            torch.testing.assert_close(val,ref,atol=2e-4,rtol=2e-4)
    return torch.cat(losses).mean().item(), max(deltas)

def main():
    torch.set_num_threads(4)
    models = {s:load(s) for s in ["base","small","large"]}
    with (OUT/"accuracy.csv").open("w",newline="") as f, (OUT/"horizons.csv").open("w",newline="") as h:
        scores,curves=csv.writer(f),csv.writer(h)
        scores.writerow(["dataset","size","dtype","backend","mode","n","window_nmse","fp32_max_abs"])
        curves.writerow(["dataset","size","dtype","backend","mode","step","horizon_ms","aligned","fixed_first","persistence","se_aligned"])
        for ds,dt in DT.items():
            z = samples(ds)
            print(ds,z.shape,flush=True)
            for size,m in models.items():
                a,d = official(m,z)
                print("official",size,a,d,flush=True)
                scores.writerow([ds,size,"fp32","upstream","full",len(z),a,d])
            obs,target = z.chunk(2,dim=2)
            torch.manual_seed(451)
            obs = obs.contiguous().cuda()
            target = target.contiguous().cuda()
            # No future-dependent scaling or synthetic noise on labels.
            obs = obs + torch.randn_like(obs)*(.01*obs.square().mean((1,2,3,4),keepdim=True)).sqrt()
            jobs = [("base","bf16",mode,True) for mode in MODES]
            jobs += [("small","bf16","full",True),("large","bf16","full",False),
                     ("small","bf16","full",False),("base","fp16","full",False),
                     ("base","bf16","full",False),("base","fp32","full",False)]
            for size,dtype,mode,sdpa in jobs:
                typ = TYPES.get(dtype,torch.float32)
                m = prepare(copy.deepcopy(models[size]),mode,sdpa).to(typ)
                p = Pathway(m,z.shape)
                y = torch.cat([p(b).float() for b in obs.to(typ).split(16)])
                a = nmse(y,target).mean().item()
                info=[ds,size,dtype,"sdpa" if sdpa else "native",mode]
                print(*info,a,flush=True)
                scores.writerow(info+[len(z),a,""])
                for j in range(target.size(2)):
                    t = target[:,:,j]
                    aligned = nmse(y[:,:,j],t)
                    fixed = nmse(y[:,:,0],t)
                    last = nmse(obs[:,:,-1],t)
                    curves.writerow(info+[j+1,(j+1)*dt,aligned.mean().item(),fixed.mean().item(),
                                          last.mean().item(),aligned.std().item()/len(z)**.5])
                f.flush()
                h.flush()

if __name__ == "__main__":
    with torch.inference_mode():
        main()
