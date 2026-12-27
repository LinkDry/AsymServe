"""Render compact companion tables from measured records without manual transcription."""
from analyze import R, D, pd
t=pd.read_csv(R/"results.csv")
h=pd.read_csv(R/"horizon.csv")
lines=[]
def write(*x):
    lines.extend([*x,""])
def row(*xs):
    lines.append("|"+"|".join(map(str,xs))+"|")
def table(header):
    row(*header.split())
    row(*["---"]*len(header.split()))
def fmt(x,n=2):
    return "—" if pd.isna(x) else f"{x:.{n}f}"
def pct(x):return fmt(x*100,3)

write("# 3.7 轮全量测点","[返回主报告](README.md) · [原始轨迹统计](test/runs.csv) · [种子聚合](test/seeds.csv) · [结果表](test/results.csv)",
      "主表按同种子三次中位数再取六种子均值。延迟为 ms，速率与吞吐均为请求/秒。GPU 尾时延包含实际执行子集的排队时间。双有效要求业务达标且未过物理窗。通过列是 18 条原始轨迹中满足 99% 的次数。横线表示无该子群。")
for g,part in t.groupby("group",sort=True):
    write("## "+g)
    table("速率 策略 有效NMSE 违约% 紧违约% 剥离% 全体P99 GPU尾P99 紧P99 执行吞吐 按时吞吐 双有效吞吐 通过/18")
    for r in part.sort_values(["rate","policy"]).itertuples():
        row(r.rate,r.policy,fmt(r.eff,5),pct(r.miss),pct(r.tight_miss),pct(r.shed),fmt(r.p99,3),fmt(r.gpu99,3),fmt(r.tight99,3),
            round(r.gpu_rps),round(r.goodput),round(r.valid_rps),r.run_pass)
    write("")
write("## v4 逐点回退","下表合并全部 18 次。两列 NMSE 均对全部到达计分。时域剥离、窗内可用 LNO 的百分比分母为全部到达。两个在窗率的分母为时域到达，分别对应实际模型执行、再加入可用 LNO。")
table("组 速率 严格NMSE LNO辅NMSE 总剥离数 时域剥离% 可用LNO% 模型在窗% 含LNO在窗%")
for r in t[t.policy=="v4"].itertuples():
    u=h[(h.group==r.group)&(h.rate==r.rate)&(h.policy=="v4")&(h.horizon!="freq")].sum(numeric_only=True)
    assert u.shed==r.total_fallback_n
    valid=u.n-u.shed-u.gpu_expired
    row(r.group,r.rate,fmt(r.raw_eff,5),fmt(r.raw_aux,5),r.total_shed_n,pct(r.total_fallback_n/16200),
        pct(r.total_in_frame_n/16200),pct(valid/u.n),pct((valid+r.total_in_frame_n)/u.n))
write("","### v4 剥离时刻分布","各负载原始请求直接合并。末列为该组回退合同的计分均值。")
table("类别 数量 已超业务期限数 辅口径NMSE")
f=pd.read_csv(R/"lno_frames.csv").query("policy=='v4'").copy()
assert f.n.sum()==t[t.policy=="v4"].total_shed_n.sum()
for k,w in f.groupby("k_shed"):
    row({0:"频域",5:"已过物理窗"}.get(k,f"第{k}帧"),w.n.sum(),w.late.sum(),fmt((w.aux*w.n).sum()/w.n.sum(),6))
write("","## 2 ms 窗口专表",
      "仅 D17、D19 和 RM_070703，合并原始请求。分母为该点 2 ms 窗口请求数。物理损失等于已执行过窗加剥离。业务成功但过窗是已执行过窗的子集。双有效再剔除业务迟到。")
table("组 速率 策略 子群数 已执行过窗% 业务成功但过窗% 剥离% 物理损失% 双有效% 严格NMSE")
for r in h[h.horizon=="2ms"].itertuples():
    row(r.group,r.rate,r.policy,r.n,pct(r.gpu_expired/r.n),pct(r.on_time_expired/r.n),pct(r.shed/r.n),
        pct((r.gpu_expired+r.shed)/r.n),pct(1-r.invalid/r.n),fmt(r.eff/r.n,5))
write("","## 批风险标记的条件方向","仅 noShed。若批内最紧有效期限无法容纳该批预算，整批打标。按请求汇总 18 次，标记只表明批中存在风险。双有效要求按时且在窗。")
table("组 速率 打标数 打标且业务违约数 违约中打标% 打标中违约% 打标中双有效%")
for (g,r),v in h[h.policy=="noShed"].groupby(["group","rate"]):
    z=v.sum(numeric_only=True)
    bad=z.flagged-z.flagged_ok
    row(g,r,int(z.flagged),int(bad),pct(bad/z.miss if z.miss else float("nan")),
        pct(bad/z.flagged if z.flagged else float("nan")),pct(z.flagged_valid/z.flagged if z.flagged else float("nan")))
(D/"tables.md").write_text("\n".join(lines)+"\n",encoding="utf8")
