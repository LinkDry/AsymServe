from base import *

def calibrate():
    from sweep import features
    from core import window
    models={s:m.to(BF) for s,m in v2models().items() if s in SIZES}
    raw=[]
    protocol=pd.read_csv(Path("reports/03/protocol.csv"))
    tables=[];lno=[]
    for ds in protocol.ds.unique():
        if ds not in DS and ds not in ('O1drone','RM_070704','SionnaRT15'):continue
        x,y,meta=data(ds)
        x=x.cuda()
        y=y.cuda()
        size,task=meta
        key=(task,*size[2:])
        f=features(x[::2].float()).cpu().numpy()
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
            tables.extend([*key,s,ds,2*i,*f[i,:2],*line] for i,line in enumerate(torch.stack([w,*steps],1).tolist()))
        print(ds,key,flush=True)
    z=pd.DataFrame(tables,columns="task T H W model ds sample td fd window k1 k2 k3 k4".split())
    meta=["task","T","H","W"]
    for key,d in z.groupby(meta):
        cuts=[np.quantile(d.loc[d.model=="little",c],np.arange(1,9)/9) for c in ("td","fd")]
        z.loc[d.index,"bin"]=9*np.searchsorted(cuts[0],d.td)+np.searchsorted(cuts[1],d.fd)
        for j in range(81):raw.append([*key,j,np.r_[cuts[0],np.inf][j//9],np.r_[cuts[1],np.inf][j%9]])
    z["bin"]=z.bin.astype(int)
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
    table=pd.DataFrame(cells,columns="task T H W model bin n window k1 k2 k3 k4".split())
    save(table,"utility.csv")
    bins=pd.DataFrame(raw,columns=meta+["bin","time_upper","freq_upper"])
    pred=table.pivot(index=meta+["bin"],columns="model",values="window")
    pred["gain"]=pred.small-pred.base
    pred["ls"]=pred.little-pred.small
    save(bins.merge(pred[["gain","ls"]].reset_index()),"bins.csv")

if __name__=="__main__":
    priority()
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        calibrate()
