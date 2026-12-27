"""Frame targets and controlled four-user ZF utility, using noise and weights from round 02."""
from engine import *
from calibrate import pd,save,META
from core import window

def zf(y,pred):
    # 250 independent random quartets of held-out windows, not co-located UEs.
    def rows(x):
        x=torch.complex(x[:,0],x[:,1])
        return x.view(-1,4,4,16,64).permute(0,2,4,1,3)
    h=rows(y)
    hp=rows(pred)
    # Unit mean per-link power per user, remove path loss but keep frequency selectivity.
    h=h/h.abs().square().mean((1,2,4),keepdim=True).sqrt()
    w=torch.linalg.pinv(hp,rtol=1e-5)
    w=w/torch.linalg.vector_norm(w,dim=-2,keepdim=True).clamp_min(1e-12)
    gain=(h@w).abs().square()*2.5
    sig=gain.diagonal(dim1=-2,dim2=-1)
    sinr=sig/(1+(gain.sum(-1)-sig).clamp_min(0))
    return torch.log2(1+sinr).sum(-1).mean(-1).cpu().numpy()

def main():
    torch.set_num_threads(1)
    models={s:m.to(BF) for s,m in v2models().items() if s in SIZES}
    groups=[]
    util=[]
    for ds,paper,dt,t,h,w in META:
        if "CE" in ds or "Argos" in ds:continue
        x,y,meta=data(ds)
        ids=np.random.default_rng(321).permutation(np.arange(1,len(x),2))
        x=x[ids].cuda()
        y=y[ids].cuda()
        for s,m in models.items():
            p=Serving(m,*meta,.25,True)
            est=torch.cat([p(v) for v in x.split(16)]).float()
            for j in range(4):
                e=window(est[:,:,j],y[:,:,j]).cpu().numpy()
                groups.extend([ds,s,i,j+1,(j+1)*dt,v] for i,v in zip(ids,e))
            if ds=="D19":
                for tag,z in [(s,est)]+([("perfect",y),("last",x[:,:,-1:].float().expand_as(y))] if s=="little" else []):
                    se=zf(y,z)
                    assert np.isfinite(se).all()
                    util.extend([tag,i,*ids[4*i:4*i+4],*r] for i,r in enumerate(se))
        print(ds,dt,flush=True)
    a=pd.DataFrame(groups,columns="ds size sample k ms nmse".split())
    a.to_csv(OUT/"frames.csv.gz",index=False,float_format="%.8g",compression={"method":"gzip","mtime":0})
    save(a.groupby(["ds","size","k","ms"]).nmse.agg(["size","mean","std"]).rename(columns={"size":"n"}).reset_index(),"age")
    b=pd.DataFrame(util,columns="model id u1 u2 u3 u4 k1 k2 k3 k4".split())
    save(b,"zf")
    print(b.groupby("model")[["k1","k2","k3","k4"]].mean())
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
