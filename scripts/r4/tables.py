"""Markdown companion to the CSV archive. All cells are generated."""
from analyze import *
from plots import labels
def render():
    lines=["# 第 4 轮逐点实测表","","[主报告](README.md) · [原始统计和聚合 CSV](derived/)","",
           "速率、执行、按时和双有效吞吐均为请求/秒，尾时延为 ms，违约、紧违约和占比为百分数。Default 对应 noShed，SLO 对应 sloOnly，Fresh 对应 v4。通过指单次业务达标率至少 99%。缺失子群以横线标记。",""]
    def row(xs):lines.append("|"+"|".join(str(x) for x in xs)+"|")
    def out(title,z,fields):
        lines.extend(["## "+title,""])
        f=fields.split()
        row([v.split("/")[0] for v in f]);row(["---"]*len(f))
        for _,a in z.iterrows():
            vals=[]
            for v in f:
                n,k,s=v.split("/")
                b=a[k]
                if pd.isna(b):vals.append("—")
                elif k=="policy":vals.append(labels.get(b,b))
                elif s=="s":vals.append(b)
                elif s=="p":vals.append(f"{100*b:.3f}")
                else:vals.append(f"{b:.{int(s)}f}")
            row(vals)
        lines.append("")
    common="组/group/s 速率/rate/0 策略/policy/s "
    metrics="有效NMSE/eff/5 P99/p99/3 违约/miss/p 紧违约/tight_miss/p 按时/goodput/0 双有效/valid_rps/0 "
    full=metrics+"通过/passed/0 次数/runs/0"
    data=read("matrix")
    for g in R:
        out("同期主表 "+g,data[(data.group==g)&data.policy.isin(MAIN)],common+full)
    out("组件消融（仅七点）",data[data.policy.isin(ABL+["edfLittle","noShed","sloOnly","v4"])&
        data.apply(lambda v:(v.group,v.rate) in POINTS,axis=1)],common+metrics+
        "频域NMSE/argos/5 频域Base/arg_base/p 全体Base/base/p 旁路/bypass/p 分桶/bucket/p")
    out("旧六种子补测 · origin 标注采集轮次",read("historical"),common+"轮次/origin/s "+metrics+"通过/passed/0")
    out("外部输入（两条驾车映射）",read("trace"),"组/group/s 策略/policy/s "+full+
        " Little/little/p Small/small/p Base/base/p 分桶/bucket/p")
    out("共置干扰（目标、校准需求和事件跨度均为百分数）",read("contend").sort_values(["group","rep","policy"]),
        common+"目标/rep/0 需求/demand/2 事件跨度/event_span/2 "+metrics+"旁路/bypass/p 误判占批比/under/p")
    out("功耗（mJ 按双有效计，J 为整次）",read("power"),common+
        "板卡W/watts/2 计数器W/counter_w/2 增量W/dynamic_w/2 J/j/2 mJ/mj/2 请求每J/valid_j/2 "+metrics)
    out("四用户 D19 同时到达，SE 单位 bit/s/Hz",read("zf"),common+
        "有效NMSE/eff/5 共同帧NMSE/common_nmse/5 组完成/complete/p 校时SE/se/4 完成组SE/conditional_se/4 同完成掩码完美CSI/matched_ceiling/4 P99/p99/3")
    out("附加 ZF 配对，Z0 同时就绪、Z3 错峰就绪",read("offset"),common+
        "请求有效NMSE/eff/5 共同帧NMSE/common_nmse/5 组完成/complete/p 校时SE/se/4 完成组SE/conditional_se/4 Base占比/base/p Little占比/little/p")
    (D/"tables.md").write_text("\n".join(lines),encoding="utf8")
if __name__=="__main__":render()
