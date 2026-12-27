"""4 virtual users arriving together. Common frame at last required reply."""
import numpy as np
import torch
def calc(y,p):
    # y,p = [quartets,user,2,4,16,64]
    def rows(x):return torch.complex(x[:,:,0],x[:,:,1]).permute(0,2,4,1,3)
    h=rows(y)
    h=h/h.abs().square().mean((1,2,4),keepdim=True).sqrt()
    w=torch.linalg.pinv(rows(p),rtol=1e-5)
    w=w/torch.linalg.vector_norm(w,dim=-2,keepdim=True).clamp_min(1e-12)
    gain=(h@w).abs().square()*2.5
    sig=gain.diagonal(dim1=-2,dim2=-1)
    noise=1+(gain.sum(-1)-sig).clamp_min(0)
    return sig,noise
def emit(server,positions,ids,arrival,end,marks):
    from collections import Counter
    ix={i:k for k,i in enumerate(positions["C"])}
    valid=[]
    for i in range(100,len(ids),4):
        finish=max(end[i:i+4])
        k=max(1,int(np.ceil((finish-arrival[i])/500)))
        ok=all(j in ix for j in range(i,i+4)) and k<=4
        if ok:valid.append((i,k))
        else:server.zw.writerow([server.job,i,k,0,0,0])
    for offset in range(0,len(valid),40):
        rows=valid[offset:offset+40]
        a=[j for i,k in rows for j in range(i,i+4)]
        shape=(-1,4,2,4,16,64)
        y=server.full[1][1][[ids[j] for j in a]].float().reshape(shape)
        p=server.out["C"][[ix[j] for j in a]].float().reshape(shape)
        for ref,x in enumerate([p,y]):
            sig,noise=calc(y,x)
            for j,(i,k) in enumerate(rows):
                s,n=sig[j,k-1],noise[j,k-1]
                se=torch.log2(1+s/n).sum(-1).mean().item()
                if ref:
                    server.zw.writerow([server.job,i,k,1,values[j],se])
                else:
                    if j==0:values=[]
                    values.append(se)
                server.raw.writerow([server.job,i,ref,*map(lambda x:format(x,".8g"),torch.stack([s,n]).flatten().tolist())])
