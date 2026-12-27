"""Choose a single nonzero lead time on development data, then freeze."""
from metrics import *
root=D/"dev"
a=pd.read_csv(root/"requests0.csv.gz",low_memory=False)
assert set(a.seed)=={7371,7372,7373} and (a["sample"]%2==0).all()
a=labels(a[a.id>=100].copy())
x=scores(a)
save(x,root/"runs.csv")
z=x.groupby(L).mean(numeric_only=True).reset_index()
save(z,root/"results.csv")
# Compare corresponding IDs, not a prediction of what would have happened on the same run.
key=["group","rate","seed","id"]
m=a.merge(a.loc[a.policy=="noShed",key+["miss","invalid"]],on=key,suffixes=("","_ref"),validate="m:1")
m["reference_fresh"]=m.shed&~m.invalid_ref
m["reference_business_ok"]=m.shed&~m.miss_ref
r=m.groupby(["policy","group","rate"]).agg(reference_fresh=("reference_fresh","mean"),reference_business_ok=("reference_business_ok","mean")).reset_index()
save(z.merge(r),root/"calibration.csv")
# Equally weight each point and traffic seed. Primary criterion is strict miss rate.
avg=z.merge(r).groupby("policy")["miss eff tight_miss shed reference_fresh reference_business_ok goodput".split()].mean()
save(avg.reset_index(),root/"selection.csv")
winner=avg.loc[["p50","p60","p90"]].sort_values(["miss","eff","reference_fresh"]).index[0]
print(avg.round(6).to_string())
print(z.pivot(index=["group","rate"],columns="policy",values="miss").round(4))
print("selected",winner)
if "--write" in sys.argv:
    with Path("scripts/r37/line.txt").open("x") as f:f.write(winner+"\n")
