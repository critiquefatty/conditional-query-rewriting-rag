"""Post-hoc grading and paired dialogue bootstrap for the dev64 screening run."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import string
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = ROOT / "independent_probes_v1"
ARCHIVE = Path(os.environ.get(
    "STATE_FEEDBACK_MULTIDOC_ARCHIVE", ROOT.parents[1] / ".runtime/multidoc/multidoc2dial.zip"
))
GRADE = ROOT / "track2_research/inputs/dev64/grade.json"
ARMS = ("arm0_baseline", "arm1_calib_filter", "arm2_transition_bank",
        "arm3_dual_space_state", "arm4_attn_window_state")
STRATA = ("All", "Turn2+", "Same", "Switch")
METRICS = ("Prior_Hit@1", "Prior_Hit@5", "Prior_MRR@5", "Prior_Recall@12",
           "Hit@1", "Hit@5", "MRR@5", "Any_Span", "All_Span",
           "Answer_Token_F1", "ROUGE-L", "Refusal")
LATENCY = ("retrieval_state_ms", "rerank_ms", "extra_llm_ms", "gen_ms", "total_ms", "extra_llm_tokens")
BOOTSTRAPS = 10_000
SEED = 12062026
EXIT_TOLERANCE = .0025


def load(path):
    return json.loads(path.read_bytes(), parse_constant=reject_constant)


def reject_constant(value):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def source_labels():
    turns = load(ROOT / "gap_replication/turns.json")
    public = {tuple(r["key"]): r["question"] for r in turns}
    labels = {tuple(r["key"]): r for r in load(GRADE)}
    passages = load(FROZEN / "passages.json")
    assert len(public) == len(labels) == 444 and public.keys() == labels.keys()
    with ZipFile(ARCHIVE) as archive:
        doc_data = json.loads(archive.read("multidoc2dial/multidoc2dial_doc.json"))["doc_data"]
        validation = archive.read("multidoc2dial/multidoc2dial_dial_validation.json").decode("utf-8")

    @lru_cache(maxsize=64)
    def dialogue(dial_id):
        prefix = re.search(r'\{\s*"dial_id"\s*:\s*' + re.escape(json.dumps(dial_id)), validation)
        assert prefix, dial_id
        value, _ = json.JSONDecoder().raw_decode(validation, prefix.start())
        assert value["dial_id"] == dial_id
        return value["turns"]

    coverage = defaultdict(list)
    for pid, p in enumerate(passages):
        domain, doc = p["domain"], p["doc_id"]
        spans = doc_data[domain][doc]["spans"]
        components = [(s, spans[s]["text_sp"].split()) for s in p["span_ids"]]
        body = [w for _, words in components for w in words]
        full = p["text"].split()
        assert body and full[-len(body):] == body, p["id"]
        offset = len(full) - len(body)
        for s, words in components:
            if words:
                coverage[(domain, doc, s)].append((pid, offset, offset+len(words)))
            offset += len(words)

    categories = {"first": "First", "continued": "Same", "switched": "Switch", "ungraded": "Ungraded"}
    references = {}
    counts = Counter()
    for key, label in labels.items():
        domain, dial_id, turn_id = key
        sequence = dialogue(dial_id)
        i = next(i for i, t in enumerate(sequence) if t["turn_id"] == turn_id)
        assert sequence[i]["role"] == "user" and sequence[i]["utterance"] == public[key], key
        agents = []
        for turn in sequence[i+1:]:
            if turn["role"] == "user":
                break
            assert turn["role"] == "agent", (key, turn["role"])
            agents.append(turn)
        gold = set(label["gold"])
        reference = label["answer"]
        stratum = categories[label["group"]]
        counts[stratum] += 1
        intervals = []
        if gold:
            assert agents and " ".join(reference.split()) == " ".join(
                word for a in agents for word in a["utterance"].split()), key
            # The paired retrieval gold is defined by the first following agent turn.
            refs = {(domain, x["doc_id"], str(x["id_sp"])) for x in agents[0]["references"]}
            intervals = [coverage[span] for span in sorted(refs)]
            assert intervals and all(intervals), key
            assert gold == {pid for candidates in intervals for pid, _, _ in candidates}, key
        else:
            assert stratum == "Ungraded" and not reference, key
        references[key] = dict(gold=gold, reference=reference, stratum=stratum, intervals=intervals)
    assert counts == {"First": 64, "Same": 269, "Switch": 105, "Ungraded": 6}, counts
    return references, passages, counts


def key_of(row):
    return tuple(row["key"])


def verify_numeric(value):
    if isinstance(value, float):
        assert math.isfinite(value), value
    elif isinstance(value, dict):
        for element in value.values():
            verify_numeric(element)
    elif isinstance(value, list):
        for element in value:
            verify_numeric(element)


def outputs(references, passages, arms=ARMS):
    words = [p["text"].split() for p in passages]
    questions = {key_of(r): r["question"] for r in load(ROOT / "gap_replication/turns.json")}
    corpus_words = set(re.findall(r"[a-z]+|\d+", " ".join(
        p["title"] + " " + p["text"] for p in passages).lower()))
    expected = defaultdict(list)
    for key in sorted(references):
        expected[key[:2]].append(key)
    turn_number = {key: i+1 for episode in expected.values() for i, key in enumerate(episode)}
    panel_text = (FROZEN / "panels.json").read_text(encoding="utf8")
    dev_start = panel_text.index("[", panel_text.index('"dev"'))
    panel, _ = json.JSONDecoder().raw_decode(panel_text, dev_start)
    hist = {key_of(r): r["hist"] for r in panel}
    result = {}
    for arm in arms:
        raw = HERE / f"{arm}.jsonl"
        rows = [json.loads(line, parse_constant=reject_constant) for line in raw.read_text(encoding="utf8").splitlines()]
        by_key = {key_of(row): row for row in rows}
        assert len(rows) == len(by_key) == 444 and by_key.keys() == references.keys(), arm
        assert len({key[:2] for key in by_key}) == 64
        for row in rows:
            key = key_of(row)
            verify_numeric(row)
            assert row["turn"] == turn_number[key], (arm, key)
            for field, n in (("prior", 12), ("pool", 12), ("ranking", 5), ("lex5", 5), ("dense5", 5)):
                ids = row[field]
                assert len(ids) == len(set(ids)) == n and all(0 <= p < len(passages) for p in ids), (arm, key, field)
            assert row["prior"][:5] == row["pool"][:5] and set(row["ranking"]) <= set(row["pool"]), (arm, key)
            assert len(row["offsets_words"]) == len(row["excerpts"]) == 5
            assert len(row["z"]) == 12 and 0 <= row["answer_tokens"] <= 80
            assert all(row[name] >= 0 for name in LATENCY)
            assert math.isclose(sum(row[name] for name in LATENCY[:4]), row["total_ms"], abs_tol=1e-8)
            for pid, start, text in zip(row["ranking"], row["offsets_words"], row["excerpts"]):
                assert 0 <= start <= max(0, len(words[pid])-100)
                assert text == passages[pid]["title"] + " | " + " ".join(words[pid][start:start+100]), (arm, key)
            if arm == ARMS[0]:
                assert row["prior_parity"] and row["prior"] == hist[key]
                assert row["dense_parity_max_abs"] <= 1e-12
            if arm == ARMS[1]:
                t = row["telemetry"]
                assert .35 <= row["alpha_t"] <= .85 and not (t["repaired_L"] and t["repaired_D"])
                assert not t["frozen"] or t["alpha_next"] == row["alpha_t"]
            if arm == ARMS[2]:
                assert row["extra_llm_tokens"] == int(row["turn"] > 1)
                if row["turn"] > 1:
                    assert row["telemetry"]["bank_size"] <= 3
                    assert math.isclose(sum(row["telemetry"][f"pi_{c}"] for c in "SDNR"), 1.)
            if arm == ARMS[3]:
                assert row["extra_llm_tokens"] <= 16
                t = row["telemetry"]
                grounded = t.get("grounded_terms", [])
                assert len(grounded) == len(set(grounded)) == t.get("grounded_tokens", 0)
                available = set(re.findall(r"[a-z]+|\d+", " ".join([questions[key], *row["excerpts"][:2]]).lower()))
                assert set(grounded) <= available and set(grounded) <= corpus_words
                assert t.get("sparse_terms_after", 0) <= 12
                assert bool(grounded) == t.get("native_vector_updated", False)
            if arm in (ARMS[0], ARMS[1], ARMS[4]):
                assert row["extra_llm_tokens"] == 0
            if arm == ARMS[4] and not row["refusal"]:
                assert math.isclose(sum(row["telemetry"]["attention_weights"]), 1.)
                assert row["extra_llm_ms"] > 0
        result[arm] = by_key
    return result


def f1_tokens(text):
    text = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def token_f1(answer, reference):
    a, r = f1_tokens(answer), f1_tokens(reference)
    overlap = sum((Counter(a) & Counter(r)).values())
    return 2 * overlap / (len(a) + len(r)) if a or r else 1.


def rouge_l(answer, reference):
    a, r = (re.findall(r"[a-z0-9]+", text.casefold()) for text in (answer, reference))
    previous = [0] * (len(r) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(r, start=1):
            current.append(previous[j-1] + 1 if x == y else max(current[-1], previous[j]))
        previous = current
    return 2 * previous[-1] / (len(a) + len(r)) if a or r else 0.


def ranks(ranking, gold):
    hit = next((j+1 for j, pid in enumerate(ranking[:5]) if pid in gold), 0)
    return float(hit == 1), float(hit > 0), 1/hit if hit else 0.


def measure(row, label):
    gold = label["gold"]
    visible = []
    windows = dict(zip(row["ranking"], row["offsets_words"]))
    for locations in label["intervals"]:
        visible.append(any(pid in windows and windows[pid] <= lo and hi <= windows[pid] + 100
                           for pid, lo, hi in locations))
    return (*ranks(row["prior"], gold), len(gold.intersection(row["prior"]))/len(gold),
            *ranks(row["ranking"], gold), float(any(visible)), float(all(visible)),
            token_f1(row["answer"], label["reference"]), rouge_l(row["answer"], label["reference"]),
            float(row["refusal"]))


def ci(sample):
    return np.percentile(sample, [2.5, 97.5], axis=0)


def paired_summary(measured, selected, cluster, weights):
    count = np.bincount(cluster[selected], minlength=weights.shape[1])
    boot_count = weights @ count
    assert np.all(boot_count > 0)
    scores = []
    for arm in ARMS:
        data = measured[arm]
        clustered = np.zeros((weights.shape[1], len(METRICS)))
        np.add.at(clustered, cluster[selected], data[selected])
        scores.append((clustered.sum(0)/count.sum(), (weights @ clustered)/boot_count[:, None]))
    base, base_boot = scores[0]
    result = {}
    for arm, (point, boot) in zip(ARMS, scores):
        bounds = ci(boot)
        delta = point - base
        paired = ci(boot - base_boot)
        result[arm] = dict(zip(METRICS, zip(point, bounds[0], bounds[1], delta, paired[0], paired[1])))
    return result


def best_threshold(margin, prior_hit, rerank_hit):
    delta = prior_hit - rerank_hit
    order = np.argsort(-margin, kind="stable")
    winners = np.flatnonzero(np.r_[margin[order[:-1]] != margin[order[1:]], True]
                             & (np.cumsum(delta[order]) >= -EXIT_TOLERANCE*len(order) - 1e-12))
    if not len(winners):
        return float(np.nextafter(1., np.inf))  # Provably disables exits when the training fold has no safe threshold.
    return float(margin[order[winners[-1]]])


def exit_stats(rows, measures, keys, mask, cluster, weights, fold):
    margin = np.asarray([rows[key]["prior_margin"] for key in keys])[mask]
    prior, reranked = measures[mask, 1], measures[mask, 5]
    cluster = cluster[mask]
    threshold = best_threshold(margin, prior, reranked)
    apparent = margin >= threshold
    skip = np.zeros(len(margin), dtype=bool)
    for i in range(8):
        holdout = fold[cluster] == i
        train = ~holdout
        cut = best_threshold(margin[train], prior[train], reranked[train])
        skip[holdout] = margin[holdout] >= cut

    def marginal_ci(values):
        summed = np.bincount(cluster, weights=values, minlength=weights.shape[1])
        count = np.bincount(cluster, minlength=weights.shape[1])
        return ci((weights @ summed) / (weights @ count))

    change = (prior-reranked) * skip
    lo_skip, hi_skip = marginal_ci(skip)
    lo, hi = marginal_ci(change)
    return dict(exit_margin_threshold=threshold, exit_dev_skip_pct=100*apparent.mean(),
                exit_dev_hit5_delta_pp=100*np.mean((prior-reranked)*apparent),
                exit_oof_skip_pct=100*skip.mean(), exit_oof_skip_lo=100*lo_skip, exit_oof_skip_hi=100*hi_skip,
                exit_oof_hit5_delta_pp=100*change.mean(), exit_oof_hit5_delta_lo=100*lo,
                exit_oof_hit5_delta_hi=100*hi, exit_oof_within_budget_pct=100*float(change.mean() >= -EXIT_TOLERANCE),
                exit_oof_ci_within_budget_pct=100*float(lo >= -EXIT_TOLERANCE))


def number(x):
    value = float(x)
    assert math.isfinite(value), x
    return f"{value:.9g}"


def write_tsv(name, fields, rows):
    destination = HERE / name
    tmp = destination.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    tmp.replace(destination)


def all_diagnostics(all_rows, measured, keys, mask, cluster, weights, fold):
    result = {}
    for arm, rows in all_rows.items():
        every = list(rows.values())
        later = [r for r in every if r["turn"] > 1]
        to_mean = {name: [row[name] for row in every] for name in (*LATENCY, "batch_wall_ms", "active_batch")}
        to_mean.update(top5_jaccard=[len(set(r["lex5"]) & set(r["dense5"])) /
                                      len(set(r["lex5"]) | set(r["dense5"])) for r in later],
                       top1_doc_disagreement_pct=[100*r["top1_doc_disagreement"] for r in later],
                       prior_top1_margin=[r["prior_margin"] for r in later],
                       prior_top1_peak=[r["prior_peak"] for r in later],
                       lex_confidence=[r["lex_confidence"] for r in later],
                       dense_confidence=[r["dense_confidence"] for r in later],
                       mean_alpha=[r["alpha_t"] for r in later],
                       lex_p_switch=[r["lex_switch"] for r in later],
                       dense_p_switch=[r["dense_switch"] for r in later])
        out = {k: (float(np.mean(values)), len(values)) for k, values in to_mean.items()}
        out.update({k: (float(v), int(mask.sum())) for k, v in exit_stats(
            rows, measured[arm], keys, mask, cluster, weights, fold).items()})
        for name in sorted({k for r in later for k in r["telemetry"]}):
            values = [r["telemetry"].get(name) for r in later]
            values = [float(v) for v in values if type(v) in (bool, int, float)]
            if name not in ("anchor_doc", "return_doc") and values:
                out[name] = (float(np.mean(values)), len(values))
        if arm == ARMS[4]:
            out["shifted_windows_per_turn"] = (float(np.mean([r["shifted_windows"] for r in later])), len(later))
            out["shifted_turn_pct"] = (100*float(np.mean([r["shifted_windows"] > 0 for r in later])), len(later))
        for field in ("prior", "pool", "ranking", "answer"):
            first = [r for r in every if r["turn"] == 1]
            agreement = sum(r[field] == all_rows[ARMS[0]][key_of(r)][field] for r in first)
            out[f"first_turn_{field}_matches"] = (float(agreement), len(first))
            if field in ("prior", "pool"):
                assert agreement == len(first) == 64, (arm, field, agreement)
        if arm == ARMS[0]:
            out["raw_prior_stable_exact"] = (float(sum(r["prior_parity"] for r in every)), len(every))
            out["raw_prior_default_exact"] = (float(sum(r["prior_default_sort_parity"] for r in every)), len(every))
            out["dense_parity_max_abs"] = (max(r["dense_parity_max_abs"] for r in every), len(every))
        result[arm] = out
    return result


def report(summary, stats, sizes, counts):
    names = dict(zip(ARMS, ("0 基线", "1 归因校准", "2 转移记忆库", "3 原生双空间", "4 注意力窗口")))
    def get(arm, name):
        return stats[arm].get(name, (0., 0))[0]

    def pair(arm, metric, stratum="Turn2+"):
        value, _, _, delta, lo, hi = summary[stratum][arm][metric]
        return f"{100*value:.2f}%" if arm == ARMS[0] else f"{100*value:.2f}%（{100*delta:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]）"

    def delta(arm, metric, stratum="Turn2+"):
        _, _, _, effect, lo, hi = summary[stratum][arm][metric]
        return f"{100*effect:+.2f} pp，95% CI [{100*lo:+.2f}, {100*hi:+.2f}]"

    def table(headers, rows):
        yield "| " + " | ".join(headers) + " |"
        yield "| " + " | ".join(["---"] * len(headers)) + " |"
        for row in rows:
            yield "| " + " | ".join(row) + " |"

    ranked = sorted(ARMS[1:], key=lambda a: (summary["Turn2+"][a]["Prior_MRR@5"][3],
                                             summary["Switch"][a]["Prior_MRR@5"][3]), reverse=True)
    decisions = {}
    for arm in ranked:
        effects = summary["Turn2+"][arm]
        primary = effects["Prior_MRR@5"]
        downstream_ok = min(effects["Hit@5"][3], effects["Answer_Token_F1"][3]) >= -.01
        decisions[arm] = "GO（独立复验）" if primary[4] > 0 and downstream_ok else "NO-GO"

    lines = [
        "# MultiDoc2Dial dev64 状态反馈筛选",
        "",
        f"五组各推理 444 轮，共 64 段对话。438 轮计分，其中首轮 {counts['First']}、后续 {sizes['Turn2+']}，"
        f"后续含 Same {sizes['Same']}、Switch {sizes['Switch']}。6 个无标签轮次保留在闭环历史和时延统计中。",
        "",
        f"以 Turn2+ 的原始融合 Prior MRR@5 为主指标。排名第一的是 **{names[ranked[0]]}**"
        f"（{delta(ranked[0], 'Prior_MRR@5')}）。" +
        ("支持送入独立复验的方向见下表。" if any(v.startswith("GO") for v in decisions.values())
         else "四个方向均未达到本报告的 GO 判据，保留 Arm 0 作为当前方案。"),
        "",
        "## 后续轮检索与回答质量",
        "",
        "括号内依次为相对 Arm 0 的百分点变化及配对 95% CI。MRR、Recall、F1 和 ROUGE-L 均按 0–100 标度展示。",
        "",
    ]
    lines.extend(table(
        ("组别", "Prior Hit@1", "Prior Hit@5", "Prior MRR@5", "Prior Recall@12"),
        ((names[a], *(pair(a, m) for m in METRICS[:4])) for a in ARMS)))
    lines.extend([""])
    lines.extend(table(
        ("组别", "重排 Hit@1", "重排 Hit@5", "重排 MRR@5", "答案 F1", "ROUGE-L", "拒答率"),
        ((names[a], *(pair(a, m) for m in ("Hit@1", "Hit@5", "MRR@5", "Answer_Token_F1", "ROUGE-L", "Refusal")))
         for a in ARMS)))
    lines.extend(["", "## 证据可见性、多样性与成本", ""])
    lines.extend(table(
        ("组别", "至少一处完整 span", "全部 span 完整", "Top-5 Jaccard", "Top-1 文档分歧",
         "检索/状态 ms", "重排 ms", "额外 LLM ms", "生成 ms", "总 ms", "额外 token"),
        ((names[a], pair(a, "Any_Span"), pair(a, "All_Span"), f"{get(a, 'top5_jaccard'):.3f}",
          f"{get(a, 'top1_doc_disagreement_pct'):.2f}%", *(f"{get(a, m):.2f}" for m in LATENCY))
         for a in ARMS)))
    lines.extend(["",
        "证据和多样性使用后续轮，证据限于有标签轮次，多样性覆盖所有后续轮。成本按 444 轮平均。"
        "各臂以最多 12 段并发对话执行，表中时延为批处理时间按活跃轮数摊销，适合比较吞吐开销。"
        "诊断 TSV 也记录每轮所在批次的平均端到端耗时。Arm 0 总时延含在线一致性断言。"
        "额外 LLM 时间含相应提示或注意力位点准备。Arm 2 每个探测记 1 个分类位点，"
        "Arm 3 记录实际输出 token（含生成的 EOS），Arm 4 只增加一次前向计算。Arm 3 的蒸馏用时包含在总时延内。",
        "",
        "### 跳过重排",
        "",
        "当原始融合 Top-1 与 Top-2 的概率差达到阈值时，直接采用原始 Top-5。"
        "在同一 dev64 上选择覆盖率最大的阈值，并约束总体 Hit@5 降幅 ≤0.25 pp。"
        "另按对话做 8 折交叉拟合，表中区间按对话配对重抽样，阈值选择过程固定在已拟合的训练折中。"
        "此为固定轨迹上的排序反事实，闭环跳过后的历史和回答质量仍需复验。需要样本外点估计与区间下界同时达标才视为安全证据。",
        "",
    ])
    lines.extend(table(
        ("组别", "全样本阈值", "拟合跳过率", "拟合 ΔHit@5", "折外跳过率 [95% CI]", "折外 ΔHit@5 [95% CI]", "折外安全证据"),
        ((names[a], f"{get(a, 'exit_margin_threshold'):.6g}", f"{get(a, 'exit_dev_skip_pct'):.2f}%",
          f"{get(a, 'exit_dev_hit5_delta_pp'):+.2f} pp",
          f"{get(a, 'exit_oof_skip_pct'):.2f}% [{get(a, 'exit_oof_skip_lo'):.2f}, {get(a, 'exit_oof_skip_hi'):.2f}]",
          f"{get(a, 'exit_oof_hit5_delta_pp'):+.2f} pp [{get(a, 'exit_oof_hit5_delta_lo'):+.2f}, {get(a, 'exit_oof_hit5_delta_hi'):+.2f}]",
          "达标" if get(a, "exit_oof_ci_within_budget_pct") else "未达标") for a in ARMS)))
    lines.extend(["", "## 方向排序与机制诊断", "",
        "按 Turn2+ Prior MRR@5 的点估计排序。当前筛选采用的 GO 判据为主指标配对 95% CI 下界大于零，"
        "且后续轮 Hit@5 与答案 F1 的点估计降幅均不超过 1 pp。", ""])
    lines.extend(table(
        ("排名", "方向", "Turn2+ Prior MRR@5 Δ", "Same Prior MRR@5 Δ", "Switch Prior MRR@5 Δ", "决定"),
        ((str(i), names[a], delta(a, "Prior_MRR@5"), delta(a, "Prior_MRR@5", "Same"),
          delta(a, "Prior_MRR@5", "Switch"), decisions[a]) for i, a in enumerate(ranked, 1))))

    a, b, c, d = ARMS[1:]
    added_cost = 100 * (get(d, "total_ms") / get(ARMS[0], "total_ms") - 1)
    lines.extend(["",
        f"- **方向 1。** 后续轮 BM25/BGE 旧状态折扣率为 {100*get(a, 'stale_L'):.1f}% / {100*get(a, 'stale_D'):.1f}%，"
        f"单侧修复率为 {100*get(a, 'repaired_L'):.1f}% / {100*get(a, 'repaired_D'):.1f}%，"
        f"平均 α 为 {get(a, 'mean_alpha'):.3f}，拒答冻结率为 {100*get(a, 'frozen'):.1f}%。"
        f"重排后 Hit@5 变化 {delta(a, 'Hit@5')}。额外生成器调用为零，当前组合的后续轮检索点估计下降。"
        "健康检查、修复与权重调整同时启用，单个步骤的贡献仍待消融。",
        f"- **方向 2。** 后续轮入库率 {100*get(b, 'archived'):.1f}%，回访混合率 {100*get(b, 'returned'):.1f}%，"
        f"平均库容量 {get(b, 'bank_size'):.2f}，平均 S/D/N/R 后验为 "
        + " / ".join(f"{100*get(b, 'pi_'+x):.1f}%" for x in "SDNR") +
        f"。Switch 原始 Prior Hit@5 变化 {delta(b, 'Prior_Hit@5', 'Switch')}。"
        "D 高度集中使转移权重接近固定。本轮没有触发回访混合，记忆库回访机制本身仍缺少实证。",
        f"- **方向 3。** 后续非拒答蒸馏平均提出 {get(c, 'proposed_tokens'):.2f} 个去重词，"
        f"证据与词表过滤后平均保留 {get(c, 'grounded_tokens'):.2f} 个。"
        f"后续轮注入系数的有效记录均值为 λL={get(c, 'lambda_L'):.3f}、λD={get(c, 'lambda_D'):.3f}。"
        f"Switch 的 Prior MRR@5 变化 {delta(c, 'Prior_MRR@5', 'Switch')}，是值得复核的子组信号。"
        f"主指标和回答 F1（{delta(c, 'Answer_Token_F1')}）几乎持平，同时增加了蒸馏开销。",
        f"- **方向 4。** 后续轮有 {get(d, 'shifted_turn_pct'):.2f}% 改动了至少一个阅读窗口。"
        f"Any-Span 变化 {delta(d, 'Any_Span')}，All-Span 变化 {delta(d, 'All_Span')}。"
        f"最明显的点估计改善来自原始排序，证据可见性与答案 F1 未同步提高，总摊销成本增加约 {added_cost:.0f}%。"
        "移窗介入较少，仍需消融才能确定 passage 重加权对原始排序改善的独立贡献。",
        "",
        "## 复现与边界",
        "",
        f"- Arm 0 稳定排序原始 Top-12 与冻结面板精确匹配 {int(get(ARMS[0], 'raw_prior_stable_exact'))}/444，"
        f"DenseV42 逐轮概率最大绝对误差 {get(ARMS[0], 'dense_parity_max_abs'):.3g}。"
        f"NumPy 默认排序逐项匹配 {int(get(ARMS[0], 'raw_prior_default_exact'))}/444，"
        "其余轮次的差异都发生在数值完全相同的排序分值上。原始 prior 指标采用冻结面板的稳定排序，五臂实际候选集均由同一个 candidate_set 生成。",
        "- 共享 Qwen3-4B-Instruct-2507 BF16、单次 55 词预览重排、最多 80 token 的贪心回答，"
        "各组仅将自身生成的回答纳入后续历史。Arm 4 在两个 dev64 实例上对照了 Qwen eager 的最后两层因果注意力，"
        "正式运行用 SDPA 加最后两层的答案行 QK 计算。",
        "- 金标 passage 与 span 来自紧随用户轮的第一条 agent 标注，438 轮逐项与 dev64 金标文件相符。"
        "参考回答为下一条用户消息前的全部 agent 话语。Span 必须在相应 passage 的实际阅读正文内完整覆盖。"
        "答案 F1 采用去标点与英语冠词的词袋重合，ROUGE-L 为未词干化最长公共子序列 F1。"
        "拒答统计覆盖标准正则和生成提示中的 “Insufficient evidence” 字面短语。",
        "- Arm 2 在检索前执行入库和回访，拒答只冻结检索后的观察更新。"
        "活动文档取 BM25 历史 belief 的文档质量最大者，无 BM25 belief 时取 BGE。回访向量为该文档按 BM25 belief 加权的 passage 向量。"
        "Arm 3 用问句长度和两个原始检索 peak 计算平滑门，按门强度缩放给定 λ，"
        "将 BM25 稀疏分数归一到当前查询的长度校正分数尺度，保留原始增益与历史分支。"
        "Arm 4 用上次实际读过的正文区间计算重叠率，所存注意力中心对应占优的子窗口。",
        f"- 置信区间使用 {BOOTSTRAPS:,} 次对话聚类配对 bootstrap，在每次抽样中对同一组对话计算所有臂的逐轮均值。"
        "各分层和指标的区间为点对点区间。筛选和早退阈值都来自 dev64，结果适用于该面板，跨数据集和多指标结论需独立复验。",
        "",
        "完整分层估计和配对区间见 `summary_all.tsv`，状态诊断与开销见 `state_diagnostics.tsv`，"
        "轮数、排序一致性、有限数值检查和文件哈希见 `verification.json`。",
        "",
    ])
    path = HERE / "screening_report_zh.md"
    tmp = path.with_suffix(".partial")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)


def main(check_only):
    labels, passages, counts = source_labels()
    print("verified annotations", dict(counts), "span coverage", sum(bool(r["intervals"]) for r in labels.values()))
    if check_only:
        return
    all_rows = outputs(labels, passages)
    keys = sorted(key for key, label in labels.items() if label["gold"])
    dialogs = {key: i for i, key in enumerate(sorted({key[:2] for key in keys}))}
    assert len(dialogs) == 64 and len(keys) == 438
    cluster = np.array([dialogs[key[:2]] for key in keys])
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(64, np.full(64, 1/64), size=BOOTSTRAPS).astype(float)
    fold = np.empty(64, dtype=int)
    fold[rng.permutation(64)] = np.arange(64) % 8
    measured = {arm: np.array([measure(rows[key], labels[key]) for key in keys]) for arm, rows in all_rows.items()}
    assert all(np.isfinite(matrix).all() for matrix in measured.values())
    selected = {"All": np.ones(len(keys), dtype=bool),
                "Turn2+": np.array([all_rows[ARMS[0]][key]["turn"] > 1 for key in keys]),
                **{s: np.array([labels[key]["stratum"] == s for key in keys]) for s in ("Same", "Switch")}}
    sizes = {stratum: int(mask.sum()) for stratum, mask in selected.items()}
    assert sizes == {"All": 438, "Turn2+": 374, "Same": 269, "Switch": 105}
    summary = {stratum: paired_summary(measured, mask, cluster, weights) for stratum, mask in selected.items()}
    stats = all_diagnostics(all_rows, measured, keys, selected["Turn2+"], cluster, weights, fold)
    launch = {}
    for arm_id, name in enumerate(ARMS):
        log = (HERE / f"arm{arm_id}.log").read_text(encoding="utf8")
        field = re.search(r"gpu=(\d+) used_mib=(\d+) arm=(\d+)", log.splitlines()[0])
        assert field, name
        gpu, initial_mib, observed_arm = map(int, field.groups())
        assert gpu == (1 if arm_id <= 2 else 2) and 0 <= initial_mib < 1000 and observed_arm == arm_id
        peaks = re.findall(r"peak_mib ([\d.]+)", log)
        assert peaks and "dialogues 64 / 64 turns 444" in log
        launch[name] = dict(device=gpu, used_mib_before_start=initial_mib, peak_torch_allocated_mib=float(peaks[-1]))
    write_tsv("summary_all.tsv", ("arm", "stratum", "metric", "n_turns", "n_dialogues", "value_pct",
                                "ci_low_pct", "ci_high_pct", "delta_pp_vs_arm0", "paired_ci_low_pp", "paired_ci_high_pp"),
              ([arm, stratum, metric, sizes[stratum], len(np.unique(cluster[selected[stratum]])),
                *[number(100*v) for v in summary[stratum][arm][metric]]]
               for arm in ARMS for stratum in STRATA for metric in METRICS))
    def diagnostic_unit(name):
        if name.endswith("_ms"):
            return "ms"
        if "delta" in name and name.startswith("exit_"):
            return "pp"
        if name.endswith("_pct") or name.startswith("exit_oof_skip_"):
            return "%"
        if (name.endswith("_matches") or name.startswith("raw_prior_") or name.startswith("dense_parity_")
                or name in ("active_batch", "extra_llm_tokens", "bank_size", "sparse_terms_before",
                            "sparse_terms_after", "grounded_tokens", "proposed_tokens", "shifted_windows_per_turn",
                            "attention_passages_ge_020", "attention_passages_ge_025")):
            return "count"
        return "fraction"

    write_tsv("state_diagnostics.tsv", ("arm", "diagnostic", "n_turns", "value", "unit"),
              ([arm, name, n, number(value), diagnostic_unit(name)]
               for arm in ARMS for name, (value, n) in stats[arm].items()))
    report(summary, stats, sizes, counts)
    artifact_names = ["summary_all.tsv", "state_diagnostics.tsv", "screening_report_zh.md"]
    verification = dict(turns_by_arm={arm: len(rows) for arm, rows in all_rows.items()}, scored=len(keys),
                        strata=sizes, finite=True, bootstrap_count=BOOTSTRAPS, seed=SEED, gpu_launch=launch,
                        prior_stable_exact=int(stats[ARMS[0]]["raw_prior_stable_exact"][0]),
                        prior_default_exact=int(stats[ARMS[0]]["raw_prior_default_exact"][0]),
                        dense_max_abs=stats[ARMS[0]]["dense_parity_max_abs"][0],
                        raw_sha256={arm: hashlib.sha256((HERE/f"{arm}.jsonl").read_bytes()).hexdigest() for arm in ARMS},
                        sha256={name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in artifact_names})
    (HERE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf8")
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-labels", action="store_true")
    arguments = parser.parse_args()
    main(arguments.check_labels)
