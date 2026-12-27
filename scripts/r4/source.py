"""Construct a trace driver. Never use CSI labels, model output or runtime to select periods."""
from plan import *
import pandas as pd,numpy as np,zipfile,requests,sys
url="https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_"
sources={"conv.csv":url+"conv.csv","code.csv":url+"code.csv",
         "5g.zip":"https://raw.githubusercontent.com/uccmisl/5Gdataset/master/5G-production-dataset.zip"}
if __name__=="__main__":
    A.mkdir(parents=True,exist_ok=True)
    info={}
    for name,u in sources.items():
        path=A/name
        if not path.exists():
            response=requests.get(u,timeout=90);response.raise_for_status();path.write_bytes(response.content)
        info[name]=dict(url=u,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    a=pd.concat([pd.read_csv(A/name,usecols=["TIMESTAMP"]).assign(stream=name.split(".")[0]) for name in ["conv.csv","code.csv"]])
    a["t"]=pd.to_datetime(a.TIMESTAMP)
    a["src"]=a.index
    a=a.sort_values(["t","stream","src"]).reset_index(drop=True)
    a["us"]=1e7*(a.t-a.t.min()).dt.total_seconds()/(a.t.max()-a.t.min()).total_seconds()
    info.update(n=len(a),first=str(a.t.min()),last=str(a.t.max()))
    assert len(a)==28185
    z=zipfile.ZipFile(A/"5g.zip")
    files=sorted(n for n in z.namelist() if n.startswith("5G-production-dataset/Download/Driving/") and n.endswith(".csv"))
    for s,path in zip([10611,10612],files[:2]):
        x=pd.read_csv(z.open(path))
        b=x.groupby(pd.to_datetime(x.Timestamp,format="%Y.%m.%d_%H.%M.%S")).Speed.mean().sort_index()
        at=(b.index-b.index.min()).total_seconds().values
        a["u"+str(s)]=np.interp(a.us,1e7*at/at[-1],b.values/b.max())
        info[str(s)]=dict(file=path,n=len(x),modes=x.NetworkMode.value_counts().to_dict(),duration=at[-1],maximum=b.max())
    profile=a[["stream","src","us","u10611","u10612"]]
    path=D/"profile.csv.gz"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path),profile)
        assert json.loads((D/"source.json").read_text())==info
    else:
        profile.to_csv(path,index=False,compression={"method":"gzip","mtime":0})
        (D/"source.json").write_text(json.dumps(info,indent=2))
    print(info)
    print(np.histogram(a.us,bins=40)[0]*4)
