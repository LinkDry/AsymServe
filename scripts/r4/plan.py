from pathlib import Path
import json,random,hashlib
D=Path("reports/04")
A=Path("E:/Projects/AsymServe-assets/trace4")
S=Path("scripts/r4")
frozen=json.loads(Path("reports/03_7/frozen.json").read_text())
R=frozen["rates"]
MAIN="little edfLittle guard whole pool noDual noPad noShape noShed sloOnly v4".split()
ABL="fifoDual edfDual blind noShadow".split()
POINTS=[("B1",1200),("B1",2000),("B1",3200),("B2",3000),("P2U",4000),("P2U",5000),("B2",6000)]
def blocks(mode):
    if mode=="matrix":
        for g,rates in R.items():
            for rate in rates:
                for seed in range(10411,10414):
                    yield g,rate,seed,0,MAIN+(ABL if (g,rate) in POINTS else [])
    if mode=="fill":
        for rep in range(3):
            for g in ("P2U","P2M"):
                for rate in R[g]:
                    for seed in frozen["test"]:
                        yield g,rate,seed,rep,["edfLittle"]+(["noDual","noPad","noShape"] if g=="P2M" or rate<4000 else [])
    if mode=="zf":
        for rate in [1200,2400,4000,6000]:
            for seed in range(10511,10515):
                yield "ZF",rate,seed,0,"little edfLittle guard whole pool noShed sloOnly v4 base".split()
    if mode=="trace":
        for g in ["T0","T1","T2"]:
            for seed in [10611,10612]:
                yield g,2818,seed,0,"noShed sloOnly edfLittle little guard whole pool noDual noPad".split()
    if mode=="power":
        for g,rate in [("B1",1200),("B1",2600),("P2U",4000)]:
            for seed in range(10711,10714):
                yield g,rate,seed,0,"base little edfLittle guard noShed noDual".split()
    if mode=="contend":
        for g,rate in [("B1",2000),("B2",3000),("P2U",4000)]:
            for seed in range(10811,10815):
                for duty in [0,20,40]:
                    yield g,rate,seed,duty,"guard little edfLittle noDual noShed".split()
    if mode=="smoke":
        yield "B1",1200,10991,0,MAIN+ABL+["base"]
def order(mode):
    rng=random.Random("r4_102_"+mode)
    b=list(blocks(mode));rng.shuffle(b)
    work=[]
    for g,r,s,i,ps in b:
        p=ps.copy();rng.shuffle(p)
        work.extend([[g,r,s,i,m] for m in p])
    return work
def sha(p):
    b=p.read_bytes()
    return hashlib.sha256(b.replace(b"\r\n",b"\n") if p.suffix in (".py",".cpp",".ps1",".csv",".txt") else b).hexdigest()
def verify():
    for file,digest in frozen["sha256_lf"].items():
        assert hashlib.sha256(Path(file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==digest,file
    assert sha(A.parent/"features16.dll")==frozen["dll"]
def manifest(mode):
    verify()
    files=[S/n for n in ("plan.py","bench.py","zf.py")]
    if mode=="trace":files.extend([S/"source.py",D/"source.json",D/"profile.csv.gz"])
    if mode in ("contend","power"):files.append(S/"sensor.py")
    if mode=="contend":files.extend([S/"load.cpp",S/"build.ps1",A/"load.dll"])
    return dict(mode=mode,primary="noShed",previous="1c6d825",jobs=order(mode),
            files={p.name:sha(p) for p in files},summary="mean over paired seeds; count all trials, no outlier exclusion")
if __name__=="__main__":
    import sys
    for m in sys.argv[1:]:
        d=manifest(m)
        with (D/(m+".json")).open("x") as f:json.dump(d,f,indent=1)
        print(m,len(d["jobs"]))
