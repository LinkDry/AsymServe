"""Verify public assets, downloading only missing WiFo-2 Dense weights."""
import hashlib, json, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(os.getenv("SOM_ROOT","E:/Projects/SoM"))
ASSET = Path(os.getenv("ASYM_ASSET",".local/assets"))
MODELS, DATASETS = ROOT, ROOT / "dataset"
if not ROOT.exists() and "SOM_ROOT" not in os.environ:
    DATASETS = Path(__file__).resolve().parents[3] / "数据资产"
    MODELS = DATASETS / "模型"
OUT=Path("reports/02")
V1=DATASETS/"RF-only_channel_dataset_for_WiFo"
V2=DATASETS/"WiFo-2"
SIZES=["tiny","little","small","base"]
def ckpt(s):
    k=f"{s.capitalize()}-dense/model_best.pkl"
    p=MODELS/"WiFo-2/WiFo-2"/k
    return p if p.is_file() else ASSET/k

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify(repo):
    session=requests.Session()
    session.mount("https://",HTTPAdapter(max_retries=3))
    r=session.get("https://huggingface.co/api/"+repo+"?blobs=true",timeout=45)
    r.raise_for_status()
    data=r.json()
    rows=[]
    for item in data["siblings"]:
        k=item["rfilename"]
        if "lfs" not in item: continue
        if repo=="models/pku-pcni-lab/WiFo-2":
            p=ckpt(k.split("-")[0])
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                file=session.get("https://huggingface.co/pku-pcni-lab/WiFo-2/resolve/"+data["sha"]+"/"+k,timeout=100)
                if file.status_code!=200: raise RuntimeError((k,file.status_code))
                assert hashlib.sha256(file.content).hexdigest()==item["lfs"]["sha256"]
                p.write_bytes(file.content)
        elif repo.startswith("models"): p=MODELS/"WiFo/WiFo"/k
        elif repo.endswith("WiFo-2"): p=V2/k
        else: p=V1/k
        h=digest(p)
        assert h==item["lfs"]["sha256"],k
        print(repo,k,"OK",flush=True)
        rows.append(dict(repo=repo,revision=data["sha"],file=k,sha256=h))
    return rows

if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:
        items=sum(pool.map(verify,["models/pku-pcni-lab/WiFo-2","models/liuboxun/WiFo",
                "datasets/liuboxun/WiFo-dataset","datasets/pku-pcni-lab/WiFo-2"]),[])
    (OUT/"inputs.json").write_text(json.dumps(items,indent=2))
