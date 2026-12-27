from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"r3"))
from engine import *
import pandas as pd
DEST=Path("reports/03_5")
def save(z,name):
    z.to_csv(DEST/name,index=False,float_format="%.9g",compression={"method":"gzip","mtime":0} if name.endswith(".gz") else None)

def calibrate():
    from sweep import features
    from core import window
    models={s:m.to(BF) for s,m in v2models().items() if s in SIZES}
    bins=pd.read_csv(OUT/"bins.csv")
    protocol=pd.read_csv(OUT/"protocol.csv")
    tables=[];lno=[]
    for ds in protocol.ds.unique():
        if ds not in DS and ds not in ('O1drone','RM_070704','SionnaRT15'):continue
        x,y,meta=data(ds)
        x=x.cuda()
        y=y.cuda()
        size,task=meta
        key=(task,*size[2:])
        d=bins[(bins.task==task)&(bins.H==size[3])&(bins.W==size[4])]
        assert len(d)==81
        f=features(x[::2].float()).cpu().numpy()
        idx=np.searchsorted(d.time_upper.values[::9],f[:,0])*9+np.searchsorted(d.freq_upper.values[:9],f[:,1])
        if task=="temporal":
            last=x[:,:,-1:].float().expand_as(y)
            err=[window(last[:,:,j],y[:,:,j]).cpu().numpy() for j in range(4)]
            lno.extend([ds,i,*line] for i,line in enumerate(zip(*err)))
        for s,m in models.items():
            p=Serving(m,*meta,.25,True)
            pred=torch.cat([p(z) for z in x[::2].split(16)])
            target=y[::2]
            w=window(pred,target)
            steps=[window(pred[:,:,j],target[:,:,j]) for j in range(4)] if task=="temporal" else [w]*4
            tables.extend([*key,s,ds,2*i,idx[i],*line] for i,line in enumerate(torch.stack([w,*steps],1).tolist()))
        print(ds,key,flush=True)
    z=pd.DataFrame(tables,columns="task T H W model ds sample bin window k1 k2 k3 k4".split())
    save(z,"calibration.csv.gz")
    save(pd.DataFrame(lno,columns="ds sample k1 k2 k3 k4".split()),"lno.csv.gz")
    cells=[]
    for keys,d in z.groupby(["task","T","H","W","model"]):
        a=d[["window","k1","k2","k3","k4"]].values
        b=d.bin.values
        for j in range(81):
            v=a[b==j]; base=a[b//9==j//9]
            if not len(base):base=a
            cells.append([*keys,j,len(v),*((v.sum(0)+5*base.mean(0))/(len(v)+5))])
    save(pd.DataFrame(cells,columns="task T H W model bin n window k1 k2 k3 k4".split()),"utility.csv")

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        calibrate()
