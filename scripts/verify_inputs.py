"""Check local inputs against LFS sha256 metadata. Does not upload data."""
import os
from pathlib import Path
import json
import hashlib
import requests

root = Path(os.getenv("SOM_ROOT","E:/Projects/SoM"))
spec = [
    ("models/liuboxun/WiFo", "8168bb2fc595558a436f40d63f6cbae06a0d19e5", "WiFo/WiFo",
     ["wifo_base.pkl","wifo_small.pkl","wifo_large.pkl"]),
    ("datasets/liuboxun/WiFo-dataset","59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6",
     "dataset/RF-only_channel_dataset_for_WiFo", ["dataset/D17/X_test.mat","dataset/D18/X_test.mat"]),
    ("models/pku-pcni-lab/WiFo-2","133910df06cb1808ed3adf3c16ca8a62a92b10fd",
     "WiFo-2/WiFo-2",["Tiny-dense/model_best.pkl"]),
    ("datasets/pku-pcni-lab/WiFo-2","d624bd7211a3c12c5599f3d0fdde16b0c452a414",
     "dataset/WiFo-2",["D17/X_test.pt"])
]
rows=[]
for name,rev,folder,files in spec:
    url=f"https://huggingface.co/api/{name}/revision/{rev}?blobs=true"
    r=requests.get(url,timeout=45)
    r.raise_for_status()
    meta=r.json()
    assert meta["sha"]==rev
    for k in files:
        directory = root/folder
        if not root.exists() and "SOM_ROOT" not in os.environ:
            shared = Path(__file__).resolve().parents[2] / "数据资产"
            directory = shared/"模型"/folder if name.startswith("models") else shared/folder.removeprefix("dataset/")
        with (directory/k).open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        assert digest==next(i for i in meta["siblings"] if i["rfilename"]==k)["lfs"]["sha256"]
        rows.append(dict(repo=name,revision=rev,file=k,sha256=digest))
        print(name,k,"OK")
Path("reports/01/inputs.json").write_text(json.dumps(rows,indent=2))
