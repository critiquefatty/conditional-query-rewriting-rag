import csv,json,zipfile,hashlib
from collections import Counter
from grade import D,lines,idx
def main():
    from plot_results import plot
    plot()
    with (D/"summary.tsv").open(encoding="utf8") as f:stats=list(csv.DictReader(f,delimiter="\t"))
    with (D/"feedback.tsv").open(encoding="utf8") as f:ex=list(csv.DictReader(f,delimiter="\t"))
    verdict=json.loads((D/"decision.json").read_bytes())
    s=["# 固定候选排序、重答门控与留一反馈的三个独立实验","",
       "三个探针使用 kitchen-liuhuayi 上经核验的 Qwen3-4B-Instruct-2507 BF16。先固定方法和判据，再将完成的逐题输出与参考标签配对。自然集保留开发集 64 段对话、444 轮和预留 E 组 100 段、679 轮，其中有据轮分别为 438 与 659。三个探针独立解释。",""]
    s+=["**三项均未达到预设 Go 门槛。** A 的两个同源实验放行了全部触发的重答。B 在 E 的切换轮多救回一个原排名 6–12 的命中，但整体 Hit@5 持平。C 的留一权重在 E 上给正确段落的平均质量较倒数排名权重提高 9.35 个百分点（95% 区间 +6.69 至 +12.07）；回写后第 2 轮起的 Hit@5 下降 1.96 个百分点（区间 −5.17 至 +1.26）。归因对当前轮金段有辨别力，跨轮收益仍未得到验证。",""]
    for p in "ABC":
        s+=["## "+p+" · "+({"A":"反事实重答门控","B":"池内排序先验","C":"留一反馈闭环"}[p]),"",
            "判定为 **"+("Go" if verdict[p] else "No-Go")+"**。","",
            "| 数据 | 分层 | 指标 | 轮数 | 对照 | 探针 | 差值及配对 95% 区间（百分点） |","|---|---|---|---:|---:|---:|---:|"]
        for r in stats:
            if r["probe"]!=p:continue
            if p=="A" and r["metric"]=="reread":continue
            if p=="B" and r["group"] not in ["Same","Switch"]:continue
            if p=="C" and r["group"] not in ["Turn2+","Gold-in-five","Gold-in-five-and-update"]:continue
            s.append(f"| {r['split']} | {r['group']} | {r['metric']} | {r['turns']} | {float(r['baseline']):.2f} | {float(r['probe_value']):.2f} | {float(r['delta']):+.2f} [{float(r['low']):+.2f}, {float(r['high']):+.2f}] |")
        if p=="A":
            a=lines(D/"A.jsonl")
            s+=["","MTRAG-UN 行为原版生成、2507 评分；matched-original 与 matched-2507 分别为两个版本生成并自行评分。原版同源判定 "+("Go" if verdict["A_original"] else "No-Go")+"；2507 同源判定 "+("Go" if verdict["A_2507"] else "No-Go")+"。"]
            for ver in ("original","2507"):
                checked=[r for r in lines(D/f"A_matched_{ver}.jsonl") if r["retry"]]
                s.append(f"- {ver} 自评时，{sum(r['accepted'] for r in checked)}/{len(checked)} 次重答通过，触发轮最小 Lift 为 {min(r['lift'] for r in checked):.4f} nat/token。")
            s+=["",f"共对 507 份缓存重答计算有证据和空证据的平均 token 对数似然。原系统触发重读 {sum(r['retry'] for r in a)} 次，零阈值门控放行 {sum(r['accepted'] for r in a)} 次。拒答指标指输出中出现原系统的明确标记 Insufficient evidence。词 F1 衡量参考措辞重合。此处缓存已有全部重答，因而测得的是采用重答的效果。"]
        if p=="B":
            s+=["","两种排序逐轮共享盲反馈对照的实际历史、文段窗口、两种排列及同一组模型分数，仅先验不同。此前缓存的候选、提示与实际历史不能逐项配对，因此本次重新计算一次两排列分数，随后两臂复用。固定池的 Hit@12 必然相同。下面统计基础排名第 6–12 位的金段在两种 reader 排序中进入前五的机会。",""]
            for split in ("dev","E"):
                ref=idx(lines(D.parent/f"{split}_ranks.jsonl")); z=lines(D/f"blind_{split}.jsonl")
                for group in ("Same","Switch"):
                    sub=[x for x in z if ref[tuple(x["key"])]["stratum"]==group]
                    def gold(x):return set(ref[tuple(x["key"])]["gold"])
                    tail=[x for x in sub if gold(x)&set(x["pool"][5:]) and not gold(x)&set(x["pool"][:5])]
                    num=[sum(bool(gold(x)&set(x[m][:5])) for x in tail) for m in ["original","mixed"]]
                    mean_eta=sum(x["eta"] for x in sub)/len(sub)
                    s.append(f"- {split} {group} 共 {len(tail)} 个尾部命中轮，原 reader 排序救回 {num[0]} 轮，混合先验救回 {num[1]} 轮。这一分层全部 {len(sub)} 轮的平均历史权重 eta 为 {mean_eta:.3f}。")
        if p=="C":
            s+=["","盲反馈按两路各自的前五名更新。实验臂给实际读入的五段正文做留一评分，用正差归一化回写两路；低增益时保留旧状态。两臂采用同一解码规则，各自生成历史。归因统计的主分母包含金段未入前五、未回写的轮次；另列金段在场的条件结果。排序基准使用归一化倒数名次。"]
            for r in ex:s.append(f"- {r['split']} 全部 {r['turns']} 轮中实际更新 {r['written']} 次，有 {r['first5_different']} 轮两臂的前五排名出现差异。")
        s.append("")
    s+=["留一差值衡量删除某段正文后，模型给同一答复分配的似然变化。它可以受措辞复现、来源重复和模型偏好影响；语义上的证据充分性需要独立核验。C 的整体干预同时改变回写对象、回写权重和是否回写，组间检索差无法区分这三项各自的贡献。","","区间按完整对话配对重采样 10,000 次。E 的 Switch 分层和尾部金段机会此前已经被用于提出假设，E 属于预留验证，并非完全未见的确认试验。三探针结果不能相加为全系统收益。没有在官方测试集选取门槛。"]
    (D/"results_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
    target=D.parents[3]/"TraceFuse_三个探针实验.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for f in D.iterdir():
            if f.is_file() and f.name not in {"vectors.npz","passages.json","panels.json","queries.json"}:z.write(f,"probes/"+f.name)
        for n in ["dev_ranks.jsonl","E_ranks.jsonl"]:z.write(D.parent/n,n)
        z.write(D.parents[1]/"cache/mtragun/labels.json","mtragun_labels.json")
    with zipfile.ZipFile(target) as z:assert not z.testzip()
    print(target)
if __name__=="__main__":main()
