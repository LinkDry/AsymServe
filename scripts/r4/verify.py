"""Verify raw archive and markdown references. Downstream files are regenerable."""
from plan import D,Path,hashlib
import re,sys
def inputs():
    for m in ["matrix","fill","zf","trace","power","contend","offset"]:
        yield D/(m+".json")
        yield from sorted((D/m).glob("*"))
    for file in ["source.json","profile.csv.gz","environment.json","limit.txt"]:
        yield D/file
def checksum(p):
    b=p.read_bytes()
    if p.suffix!=".gz":b=b.replace(b"\r\n",b"\n")
    return hashlib.sha256(b).hexdigest()
if __name__=="__main__":
    items=[f"{checksum(p)}  {p.as_posix()}" for p in inputs()]
    path=D/"raw.sha256"
    if "--write" in sys.argv:
        with path.open("x",encoding="utf8") as f:f.write("\n".join(items)+"\n")
    assert path.read_text(encoding="utf8").splitlines()==items
    print(len(items),"raw files PASS")
    for file in [Path("README.md"),D/"README.md",D/"tables.md"]:
        for link in re.findall(r"\]\(([^)]+)\)",file.read_text(encoding="utf8")):
            assert link.startswith("https://") or (file.parent/link).exists(),link
    print("links PASS")
