"""Pre-test manifest. The live test refuses drift in its measured inputs or dispatch code."""
from dispatch import *
from run import jobs
def record():
    paths=[Path("scripts/r35")/(k+".py") for k in ("dispatch","prep","run","lock")]
    paths+=[Path("scripts/r3")/k for k in ("service.py","engine.py","features.c")]
    paths+=[OUT/f for f in ("bins.csv","protocol.csv","selector.csv")]
    paths+=[DEST/f for f in ("host.csv","utility.csv","split_time.csv")]
    digest=lambda p:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return dict(settings=CONFIG,calibration=list(TUNE),test=list(TEST),rates=RATES,
        primary="v2: EDF prefix up to depth 4, anchored compatible fill above 4, no split",gated="gate",
        jobs=len(jobs("test")),order_rng=877,eval_id_min=100,requests=N,
        sha256_lf={str(p.as_posix()):digest(p) for p in paths})
def verify():
    assert record()==json.loads((DEST/"frozen.json").read_text())
    assert not set(TUNE)&set(TEST)
if __name__=="__main__":
    if "--write" in sys.argv:
        with (DEST/"frozen.json").open("x") as f:json.dump(record(),f,indent=2)
    verify()
    print("matched")
