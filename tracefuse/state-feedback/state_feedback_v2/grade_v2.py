"""Post-hoc annotation join, dialogue-clustered paired inference and report."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import re
import sys
from zipfile import ZipFile

import numpy as np

from protocol_v2 import (ARMS, FROZEN, HERE, MODEL, PANELS, SCREEN, SIZES, episodes,
                         output_dir, sha256, write_json)

sys.path.insert(0, str(SCREEN))
import grade_screen as reference

SEED = 12062026
BOOTSTRAPS = 10_000
STRATA = ("All", "Turn2+", "Same", "Switch")
QUALITY = reference.METRICS + ("Top-5_Jaccard", "Top-1_Doc_Disagreement", "dense_p_switch", "lex_p_switch")
EFFICIENCY = ("retrieval_state_ms", "rerank_ms", "rerank_tokens", "rerank_padded_tokens",
              "gen_with_hook_ms", "hook_overhead_ms", "gen_prompt_ms", "total_ms",
              "pct_0pass", "pct_6cand", "pct_12cand")
FACTORIAL = {
    "level1_main": (-.5, .5, -.5, .5),
    "level2_main": (-.5, -.5, .5, .5),
    "level1_x_level2": (1., -1., -1., 1.),
}
PUBLIC_SPLIT = {"dev": "dev64", "E": "E"}


def rows(path):
    return [json.loads(line, parse_constant=reference.reject_constant)
            for line in path.read_bytes().splitlines()]


def check_latency_accounting(completed):
    # Total is measured at batch scope. Rerank time is assigned only to rows
    # actually sent through the reranker, so equality also holds at batch scope.
    cursor = 0
    while cursor < len(completed):
        n = completed[cursor]["active_batch"]
        group = completed[cursor:cursor+n]
        assert len(group) == n and all(r["active_batch"] == n for r in group)
        assert len({r["turn"] for r in group}) == 1
        total = sum(r["total_ms"] for r in group)
        components = sum(r["rerank_ms"] + r["gen_with_hook_ms"] + r["retrieval_state_ms"] for r in group)
        assert math.isclose(total, components, abs_tol=1e-7)
        cursor += n


def panel_labels(split):
    text = PANELS.read_text(encoding="utf8")
    position = text.index("[", text.index(json.dumps(split)))
    panel, _ = json.JSONDecoder().raw_decode(text, position)
    return {tuple(r["key"]): r for r in panel}


def archive_labels(split, passages, public, panel):
    # E is the pre-reserved 100-dialogue subset of the training archive.
    # Decode only named records from the selected member.
    source = "validation" if split == "dev" else "train"
    with ZipFile(reference.ARCHIVE) as archive:
        dialogues = archive.read(f"multidoc2dial/multidoc2dial_dial_{source}.json").decode("utf8")
        doc_data = json.loads(archive.read("multidoc2dial/multidoc2dial_doc.json"))["doc_data"]
    reserved = {}
    if split == "E":
        reserved = {(r["domain"], r["dial_id"]): r for r in rows(MODEL.parent/"e_reserved.jsonl")}
        assert len(reserved) == 100 and reserved.keys() == {key[:2] for key in public}

    def dial(domain, dial_id):
        mark = re.search(r'\{\s*"dial_id"\s*:\s*' + re.escape(json.dumps(dial_id)), dialogues)
        assert mark, (domain, dial_id)
        dialogue, _ = json.JSONDecoder().raw_decode(dialogues, mark.start())
        assert dialogue["dial_id"] == dial_id
        if reserved:
            assert dialogue["turns"] == reserved[domain, dial_id]["turns"]
        return dialogue["turns"]

    locations = defaultdict(list)
    for pid, p in enumerate(passages):
        domain, doc = p["domain"], p["doc_id"]
        spans = doc_data[domain][doc]["spans"]
        constituents = [(str(id_), spans[str(id_)]["text_sp"].split()) for id_ in p["span_ids"]]
        body = [word for _, words in constituents for word in words]
        words = p["text"].split()
        assert body and words[-len(body):] == body
        offset = len(words) - len(body)
        for span, words in constituents:
            if words:
                locations[(domain, doc, span)].append((pid, offset, offset+len(words)))
            offset += len(words)

    labels = {}
    for group in episodes(split):
        domain, dial_id = group[0]["key"][:2]
        sequence = dial(domain, dial_id)
        last_docs = None
        for turn_number, row in enumerate(group, 1):
            key = tuple(row["key"])
            j = next(i for i, t in enumerate(sequence) if t["turn_id"] == key[2])
            assert sequence[j]["role"] == "user" and sequence[j]["utterance"] == public[key]
            agents = []
            for turn in sequence[j+1:]:
                if turn["role"] == "user":
                    break
                assert turn["role"] == "agent", key
                agents.append(turn)
            refs = {(domain, x["doc_id"], str(x["id_sp"])) for x in agents[0]["references"]} if agents else set()
            intervals = [locations[span] for span in sorted(refs)]
            assert all(intervals), (key, refs)
            gold = {pid for interval in intervals for pid, _, _ in interval}
            if "gold" in panel[key]:
                assert gold == set(panel[key]["gold"]), (key, gold, panel[key]["gold"])
            docs = {doc for _, doc, _ in refs}
            stratum = "Ungraded"
            if gold:
                if turn_number == 1:
                    stratum = "First"
                elif docs == last_docs:
                    stratum = "Same"
                else:
                    stratum = "Switch"
                last_docs = docs
            stored = panel[key].get("group", panel[key].get("stratum"))
            if gold and isinstance(stored, str):
                conventional = {"first": "First", "continued": "Same", "same": "Same",
                                "switched": "Switch", "switch": "Switch"}
                category = conventional.get(stored.casefold())
                if category is not None:
                    stratum = category
            answer = " ".join(t["utterance"] for t in agents) if gold else ""
            labels[key] = dict(gold=gold, reference=answer, stratum=stratum, intervals=intervals)
    return labels


def verify_outputs(split, arms, labels, passages):
    expected = {tuple(r["key"]): j for group in episodes(split) for j, r in enumerate(group, 1)}
    starts = [p["text"].split() for p in passages]
    prior_run = {}
    if split == "dev":
        prior_run = {tuple(row["key"]): row for row in rows(SCREEN/"arm0_baseline.jsonl")}
        assert prior_run.keys() == expected.keys()
    configs, launch, all_rows, baseline_parity = {}, {}, {}, {}
    out = output_dir(split)
    for arm in arms:
        raw = out / f"{arm}.jsonl"
        completed = rows(raw)
        check_latency_accounting(completed)
        by_key = {tuple(r["key"]): r for r in completed}
        assert len(completed) == len(by_key) == SIZES[split][1]
        assert by_key.keys() == labels.keys() == expected.keys()
        baseline_counts = Counter()
        log_path = HERE / f"{split}_arm{ARMS.index(arm)}.log"
        log = log_path.read_text(encoding="utf8")
        m = re.search(r"gpu=(\d+) used_mib=(\d+) job=arm", log)
        assert m
        gpu, used = map(int, m.groups())
        assert gpu in (1, 2) and used < 1000
        if split == "E":
            assert gpu == (1 if ARMS.index(arm) in (0, 1, 2) else 2)
        peaks = re.findall(r"peak_mib ([\d.]+)", log)
        assert peaks, log_path
        launch[arm] = dict(gpu=gpu, used_mib_before_launch=used, peak_torch_allocated_mib=float(peaks[-1]))
        configs[arm] = reference.load(raw.with_suffix(".config.json"))["frozen_sha256"]
        for key, r in by_key.items():
            reference.verify_numeric(r)
            assert r["turn"] == expected[key]
            for name, count in (("prior", 12), ("pool", 12), ("ranking", 5), ("lex5", 5), ("dense5", 5)):
                values = r[name]
                assert len(values) == len(set(values)) == count and all(0 <= p < len(passages) for p in values)
            assert r["pool"][:5] == r["prior"][:5] and set(r["ranking"]) <= set(r["pool"])
            assert r["shifted_windows"] == 0
            assert len(r["ranking"]) == len(r["offsets_words"]) == len(r["excerpts"])
            for pid, start, text in zip(r["ranking"], r["offsets_words"], r["excerpts"]):
                assert 0 <= start <= max(0, len(starts[pid])-100)
                assert text == passages[pid]["title"] + " | " + " ".join(starts[pid][start:start+100])
            assert r["p_switch_raw_query_parity"] and r["effective_gain_raw_query_parity"]
            assert all(r[f"extra_{name}"] == 0 for name in ("forward_passes", "decode_tokens", "bge_calls"))
            count = r["rerank_candidates"]
            should_route = arm == ARMS[4] and r["turn"] >= 2
            expected_route = 0 if should_route and r["prior_margin"] >= .28 else (
                6 if should_route and r["top6_mass"] >= .80 else 12)
            assert count == expected_route and len(r["z"]) == count
            if count == 0:
                assert r["ranking"] == r["pool"][:5] and r["rerank_ms"] == r["rerank_tokens"] == 0
            else:
                assert 0 < r["rerank_tokens"] <= r["rerank_padded_tokens"]
            assert 0 <= r["answer_tokens"] <= 80
            assert 0 <= r["hook_overhead_ms"] <= r["gen_with_hook_ms"]
            if r["frozen"]:
                assert r["refusal"] and r["lex_applied_gain"] == r["dense_applied_gain"] == 0
                assert not r["sparse_terms_added"] and not r["dense_state_updated"]
            assert r["frozen"] == (arm != ARMS[0] and r["refusal"])
            attn = r["attention_weights"]
            if arm == ARMS[0] or r["answer_tokens"] == 0:
                assert attn is None
            else:
                assert len(attn) == 5 and min(attn) >= 0 and math.isclose(sum(attn), 1)
            assert len(r["sparse_terms_added"]) <= 8 and r["sparse_state_size"] <= 12
            if r["sparse_terms_added"]:
                grounded = set(re.findall(r"[a-z]+|\d+", " ".join(r["excerpts"]).casefold()))
                assert set(r["sparse_terms_added"]) <= grounded
            if prior_run and arm == ARMS[0]:
                for field in ("prior", "pool", "ranking", "excerpts", "offsets_words", "answer"):
                    baseline_counts[field] += r[field] == prior_run[key][field]
        if baseline_counts:
            assert all(baseline_counts[field] == len(by_key) for field in ("prior", "pool", "ranking", "excerpts", "offsets_words"))
            baseline_parity = dict(baseline_counts)
        all_rows[arm] = by_key
    hashes = configs[arms[0]]
    assert all(other == hashes for other in configs.values())
    for arm, by_key in all_rows.items():
        for key, baseline in all_rows[ARMS[0]].items():
            if baseline["turn"] == 1:
                assert by_key[key]["pool"] == baseline["pool"]
                assert by_key[key]["prior"] == baseline["prior"]
    return all_rows, launch, hashes, baseline_parity


def measures(row, label):
    lex, dense = set(row["lex5"]), set(row["dense5"])
    return (*reference.measure(row, label), len(lex & dense)/len(lex | dense),
            row["top1_doc_disagreement"], row["dense_p_switch"], row["lex_p_switch"])


def perf(row):
    return (*(row[name] for name in EFFICIENCY[:-3]),
            *(row["rerank_candidates"] == n for n in (0, 6, 12)))


def number(value):
    assert math.isfinite(value), value
    return f"{value:.10g}"


def tsv(name, fields, data):
    path = HERE / name
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf8", newline="") as stream:
        out = csv.writer(stream, delimiter="\t", lineterminator="\n")
        out.writerow(fields)
        out.writerows(data)
    temp.replace(path)


def estimate(matrix, selected, cluster, weights):
    assert np.isfinite(matrix).all()
    sums = np.zeros((weights.shape[1], matrix.shape[1]))
    np.add.at(sums, cluster[selected], matrix[selected])
    counts = np.bincount(cluster[selected], minlength=weights.shape[1])
    denominators = weights @ counts
    assert np.all(denominators > 0)
    return sums.sum(axis=0) / counts.sum(), (weights @ sums) / denominators[:, None]


def inference_table(all_rows, labels, quality):
    keys = sorted(k for k, v in labels.items() if v["gold"] or not quality)
    baseline = all_rows[ARMS[0]]
    dialogues = {g: i for i, g in enumerate(sorted({k[:2] for k in labels}))}
    n = len(dialogues)
    cluster = np.array([dialogues[k[:2]] for k in keys])
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=BOOTSTRAPS).astype(float)
    masks = {"All": np.ones(len(keys), dtype=bool),
             "Turn2+": np.array([baseline[k]["turn"] > 1 for k in keys]),
             **{s: np.array([labels[k]["stratum"] == s for k in keys]) for s in ("Same", "Switch")}}
    metrics = QUALITY if quality else EFFICIENCY
    matrix = {arm: np.array([(measures(data[k], labels[k]) if quality else perf(data[k])) for k in keys])
              for arm, data in all_rows.items()}
    entries = []
    points = {}
    for stratum, mask in masks.items():
        estimate_by_arm = {arm: estimate(m, mask, cluster, weights) for arm, m in matrix.items()}
        point_base, boot_base = estimate_by_arm[ARMS[0]]
        samples = {arm: (p, b, p-point_base, b-boot_base) for arm, (p, b) in estimate_by_arm.items()}
        if all(arm in samples for arm in ARMS[:4]):
            for contrast, coefficients in FACTORIAL.items():
                p, b = (sum(c*estimate_by_arm[a][i] for c, a in zip(coefficients, ARMS[:4])) for i in (0, 1))
                samples[contrast] = (p, b, p, b)
        if ARMS[4] in samples:
            p, b = (estimate_by_arm[ARMS[4]][i]-estimate_by_arm[ARMS[3]][i] for i in (0, 1))
            samples["fast_minus_joint"] = (p, b, p, b)
        for name, (p, b, delta, paired) in samples.items():
            low, high = reference.ci(b)
            dlow, dhigh = reference.ci(paired)
            for i, metric in enumerate(metrics):
                scale = 100 if quality and not metric.endswith("p_switch") or metric.startswith("pct_") else 1
                unit = ("%" if scale == 100 else "ms" if metric.endswith("_ms") else
                        "tokens" if metric.endswith("tokens") else "fraction")
                values = [float(scale*x[i]) for x in (p, low, high, delta, dlow, dhigh)]
                points[name, stratum, metric] = values
                entries.append([name, stratum, metric, int(mask.sum()), len(np.unique(cluster[mask])),
                                unit, *(number(x) for x in values)])
    return entries, points, {stratum: int(mask.sum()) for stratum, mask in masks.items()}


def extra_diagnostics(all_rows):
    extra = []
    for arm, data in all_rows.items():
        for stratum in ("All", "Turn2+"):
            rr = [r for r in data.values() if stratum == "All" or r["turn"] > 1]
            totals = dict(rerank_tokens_total=sum(r["rerank_tokens"] for r in rr),
                          rerank_padded_tokens_total=sum(r["rerank_padded_tokens"] for r in rr),
                          rerank_generated_tokens_total=0,
                          rerank_turns_0pass=sum(r["rerank_candidates"] == 0 for r in rr),
                          rerank_turns_6cand=sum(r["rerank_candidates"] == 6 for r in rr),
                          rerank_turns_12cand=sum(r["rerank_candidates"] == 12 for r in rr),
                          raw_switch_parity_turns=sum(r["p_switch_raw_query_parity"] for r in rr),
                          raw_gain_parity_turns=sum(r["effective_gain_raw_query_parity"] for r in rr),
                          refusal_freeze_turns=sum(r["frozen"] for r in rr),
                          no_content_token_turns=sum(r["empty_attention"] for r in rr),
                          shifted_windows_total=sum(r["shifted_windows"] for r in rr))
            extra.extend([arm, stratum, k, len(rr), len({tuple(r["key"][:2]) for r in rr}), "count",
                          number(v), "", "", "", "", ""] for k, v in totals.items())
    return extra


def grade(split, arms):
    public = {tuple(r["key"]): r["question"] for group in episodes(split) for r in group}
    if split == "E":
        dev_dialogues = {tuple(group[0]["key"][:2]) for group in episodes("dev")}
        assert dev_dialogues.isdisjoint({key[:2] for key in public})
    passages = reference.load(FROZEN/"passages.json")
    panel = panel_labels(split)
    assert panel.keys() == public.keys()
    labels = archive_labels(split, passages, public, panel)
    if split == "dev":
        dev_labels, _, counts = reference.source_labels()
        assert labels.keys() == dev_labels.keys()
        for key in labels:
            assert labels[key]["gold"] == dev_labels[key]["gold"]
            assert " ".join(labels[key]["reference"].split()) == " ".join(dev_labels[key]["reference"].split())
        labels = dev_labels
    else:
        counts = Counter(label["stratum"] for label in labels.values())
    assert sum(bool(v["gold"]) for v in labels.values()) == SIZES[split][2], counts
    all_rows, launch, hashes, parity = verify_outputs(split, arms, labels, passages)
    quality, qpoints, strata = inference_table(all_rows, labels, True)
    efficiency, epoints, native_counts = inference_table(all_rows, labels, False)
    prefix = PUBLIC_SPLIT[split]
    headings = ("arm_or_contrast", "stratum", "metric", "n_turns", "n_dialogues", "unit", "value",
                "ci_low", "ci_high", "delta_vs_arm0", "paired_ci_low", "paired_ci_high")
    tsv(f"{prefix}_summary.tsv", headings, quality)
    state = [entry for entry in quality if entry[2] in QUALITY[-4:]]
    tsv(f"{prefix}_diagnostics.tsv", headings, efficiency + state + extra_diagnostics(all_rows))
    result = dict(split=split, scored_strata=strata, natural_strata=native_counts, reference_counts=dict(counts),
                  n_dialogues=len({key[:2] for key in public}),
                  disjoint_from_dev=True if split == "E" else None,
                  turns_by_arm={arm: len(data) for arm, data in all_rows.items()}, arm0_round1_exact=parity,
                  gpu_launch=launch, frozen_sha256=hashes, finite_numeric=True, nan_count=0,
                  raw_sha256={arm: sha256(output_dir(split)/f"{arm}.jsonl") for arm in arms})
    print(prefix, "counts", strata, "exact Arm 0 parity", parity, flush=True)
    return qpoints, epoints, result


def decision(quality, verification):
    candidates = {}
    for arm in (ARMS[1], ARMS[3]):
        mrr = quality[arm, "Turn2+", "Prior_MRR@5"][3]
        f1 = quality[arm, "Turn2+", "Answer_Token_F1"][3]
        candidates[arm] = dict(prior_mrr_delta_pp=mrr, answer_f1_delta_pp=f1,
                               eligible=mrr >= 1-1e-12 and f1 >= -.25-1e-12)
    eligible = [arm for arm, info in candidates.items() if info["eligible"]]
    winner = max(eligible, key=lambda arm: (candidates[arm]["prior_mrr_delta_pp"],
                                            candidates[arm]["answer_f1_delta_pp"])) if eligible else None
    # Confirm the winner once, and retain both pre-registered comparison arms.
    requested = [ARMS[i] for i in (0, 1, 3, 4)] if winner else []
    return dict(triggered=bool(winner), winner=winner, candidates=candidates, requested_arms=requested,
                frozen_sha256=verification["frozen_sha256"])


def signed(value):
    return f"{value:+.2f}"


def cell(points, arm, stratum, metric):
    value, _, _, delta, low, high = points[arm, stratum, metric]
    return f"{value:.2f}（{signed(delta)}，[{signed(low)}, {signed(high)}]）"


def interval_statement(values):
    if values[4] > 0:
        return "配对区间全为正"
    if values[5] < 0:
        return "配对区间全为负"
    return "配对区间包含零"


def verify_model_weights():
    manifest = reference.load(MODEL.parent/"model_manifest.json")
    files = {entry["path"]: entry["lfs"]["oid"]
             for entry in manifest if entry["path"].endswith(".safetensors")}
    assert len(files) == 3
    observed = {name: sha256(MODEL/name) for name in files}
    assert observed == files
    return dict(revision=(MODEL/"VERIFIED").read_text(encoding="utf8").strip(), shard_sha256=observed)


def report(dev, e, frozen, hook):
    q, p, ver = dev
    max_full = hook["independent_teacher_forced_max_abs_passage"]
    gen_gap = hook["median_paired_overhead_ms_per_turn"]
    on = float(np.median([trial["on_ms"] for trial in hook["timings_ms_per_turn"]]))
    off = float(np.median([trial["off_ms"] for trial in hook["timings_ms_per_turn"]]))
    text = [
        "# 双层注意力状态反馈验证",
        "",
        f"dev64 完成 {ver['natural_strata']['All']} 轮，其中 {ver['scored_strata']['All']} 轮有评分标签。"
        "五个臂使用 Qwen3-4B-Instruct-2507 BF16、同一批大小上限 12、同一 55 词选段窗口及当前问题匹配的 100 词阅读窗口。"
        "对照臂的候选池、重排前排序和重排后排序各有 444/444 轮与上一轮完全一致。",
        "",
        "## 解码钩子的数值与时延",
        "",
        f"三个不同长度的真实提示组成一个左填充批次。与实际 SDPA 生成轨迹的独立事后 eager 运算相比，"
        f"段落权重最大绝对误差为 {hook['max_abs_passage']:.3g}，片段内 token 最大绝对误差为 "
        f"{hook['max_abs_excerpt_token']:.3g}。答案文本及完整生成 token ID 均逐项一致。",
        "",
        f"另一次将提示和答案拼接、独立计算整网的 teacher-forced prefill，段落权重最大差为 {max_full:.5f}。"
        "该差值超过 0.002。即使最后两层的残差流保持 SDPA，差异仍在。"
        "因此精确性结论限定于实际缓存式生成轨迹，独立整网 prefill 不能作为数值等价替代。",
        "",
        "归因采用预测非特殊答案 token 的查询行，首个查询来自提示末位。随后使用缓存解码查询，排除 EOS 预测。"
        "上一轮采用实际答案 token 的查询行，两者在边界位置不同。",
        f"四次配对交替计时中，钩子开启和关闭的中位数分别为 {on:.2f} 和 {off:.2f} ms/轮，"
        f"配对差中位数为 {gen_gap:.2f} ms/轮。正式实验的钩子 GPU 事件时长与样本上的端到端差另行列示。"
        "正式推理附加模型前向、生成 token 和 BGE 编码调用均为零。",
        "",
        "## dev64 的 2×2 结果",
        "",
        "表中给出 Turn2+ 百分值及相对对照的百分点差，方括号为 95% 对话聚类配对区间。",
        "",
        "| 实验臂 | 先验 MRR@5 | 重排后 MRR@5 | 答案 token F1 |",
        "|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        cells = [cell(q, arm, "Turn2+", metric) for metric in ("Prior_MRR@5", "MRR@5", "Answer_Token_F1")]
        text.append(f"| {arm} | " + " | ".join(cells) + " |")
    text += ["", "下表给出跨另一因子两水平平均的主效应，以及两个因子同时开启的交互效应，单位为百分点。",
             "", "| 效应 | 先验 MRR@5 | 重排后 MRR@5 | 答案 token F1 |",
             "|---|---:|---:|---:|"]
    for contrast, name in zip(FACTORIAL, ("段落信念主效应", "双空间表征主效应", "交互效应")):
        values = [q[contrast, "Turn2+", metric] for metric in ("Prior_MRR@5", "MRR@5", "Answer_Token_F1")]
        text.append(f"| {name} | " + " | ".join(f"{signed(v[0])} [{signed(v[1])}, {signed(v[2])}]" for v in values) + " |")
    text.append("")
    for contrast, name in zip(FACTORIAL, ("段落信念主效应", "双空间表征主效应", "交互效应")):
        value = q[contrast, "Turn2+", "Prior_MRR@5"]
        text.append(f"- 先验 MRR@5 的{name}为 {signed(value[0])} pp，{interval_statement(value)}。")
    joint = ARMS[3]
    same, switch = (q[joint, s, "Prior_MRR@5"] for s in ("Same", "Switch"))
    any_span, all_span, refusals = (q[joint, "Turn2+", metric] for metric in ("Any_Span", "All_Span", "Refusal"))
    text += [
        "",
        f"完整双层臂相对对照在 Same 和 Switch 的先验 MRR@5 分别变化 "
        f"{signed(same[3])} 和 {signed(switch[3])} pp。两层的配对区间分别为 "
        f"[{signed(same[4])}, {signed(same[5])}] 和 [{signed(switch[4])}, {signed(switch[5])}] pp。"
        f"Turn2+ 的至少一个跨度可见率、全部跨度可见率和拒答率分别变化 "
        f"{signed(any_span[3])}、{signed(all_span[3])} 和 {signed(refusals[3])} pp。",
    ]
    text += ["", "盲回写对照在拒答时仍按原规则更新。其余臂拒答时冻结两路状态，"
             "因此相对对照的比较和 2×2 对比也包含此规则差异。",
             "",
             "各臂在同一轮、同一既有信念下，状态注入前后原始查询的切换统计量及增益逐项相同。"
             "跨臂平均切换概率可随历史信念或拒答轨迹改变。",
             ""]
    for arm in ARMS:
        dp = q[arm, "Turn2+", "dense_p_switch"][0]
        lp = q[arm, "Turn2+", "lex_p_switch"][0]
        text.append(f"- {arm} 的 Turn2+ BGE / BM25 切换概率均值为 {dp:.4f} / {lp:.4f}。")
    text += ["", "## 自适应重排", ""]
    for split_name, bundle in (("dev64", dev), ("E", e)):
        if bundle is None:
            continue
        qq, pp, vv = bundle
        counts = vv["natural_strata"]["All"]
        route = [pp[ARMS[4], "All", f"pct_{size}"][0] for size in ("0pass", "6cand", "12cand")]
        later_route = [pp[ARMS[4], "Turn2+", f"pct_{size}"][0] for size in ("0pass", "6cand", "12cand")]
        joint_r, fast_r = (pp[a, "All", "rerank_tokens"][0] for a in (ARMS[3], ARMS[4]))
        joint_p, fast_p = (pp[a, "All", "rerank_padded_tokens"][0] for a in (ARMS[3], ARMS[4]))
        delta = pp["fast_minus_joint", "All", "total_ms"]
        fast_ms = pp[ARMS[4], "All", "total_ms"][0]
        joint_ms = pp[ARMS[3], "All", "total_ms"][0]
        quality = qq["fast_minus_joint", "Turn2+", "Answer_Token_F1"]
        text += [
            f"- {split_name} 的 0-pass、6 候选、12 候选比例依次为 {route[0]:.2f}%、{route[1]:.2f}%、{route[2]:.2f}%。"
            f"仅计 Turn2+ 时为 {later_route[0]:.2f}%、{later_route[1]:.2f}%、{later_route[2]:.2f}%。"
            f"重排实际输入 token 总数由 {round(joint_r*counts):,} 降至 {round(fast_r*counts):,}，"
            f"计入批内填充则由 {round(joint_p*counts):,} 变为 {round(fast_p*counts):,}。"
            "同批保留长提示时，短路径未必降低张量宽度。"
            f"端到端摊销时间为 {joint_ms:.2f} → {fast_ms:.2f} ms/轮，"
            f"配对差 {signed(delta[0])} ms，95% 区间 [{signed(delta[1])}, {signed(delta[2])}]。"
            f"Turn2+ 答案 F1 相对完整双层臂的差为 {signed(quality[0])} pp，"
            f"95% 区间 [{signed(quality[1])}, {signed(quality[2])}]。"
        ]
    text += ["", "## 未见 E 面板确认", ""]
    for arm, candidate in frozen["candidates"].items():
        text.append(f"- {arm} 在 dev64 的 Turn2+ 先验 MRR@5 和答案 F1 分别变化 "
                    f"{signed(candidate['prior_mrr_delta_pp'])} 和 {signed(candidate['answer_f1_delta_pp'])} pp。"
                    f"{'达到' if candidate['eligible'] else '未达到'}冻结确认门槛。")
    if e is None:
        text += ["", "E 未触发。预设门槛为先验 MRR@5 至少提高 1.0 pp，且答案 token F1 下降至多 0.25 pp。"]
    else:
        eq, _, ev = e
        assert ev["frozen_sha256"] == ver["frozen_sha256"]
        text += ["", f"按 dev64 先验 MRR@5 选定 {frozen['winner']}。E 按原配置执行四个预定臂，"
                 f"覆盖 100 段对话、{ev['natural_strata']['All']} 轮和 {ev['scored_strata']['All']} 个评分轮。"
                 "E 参考答案取自 MultiDoc2Dial 训练分片中预先保留的 100 段对话，"
                 "逐条与预留文件核对。金段和完整词跨度用于事后评分。",
                 "", "| 实验臂 | Turn2+ 先验 MRR@5 | Turn2+ 重排后 MRR@5 | Turn2+ 答案 token F1 |",
                 "|---|---:|---:|---:|"]
        for arm in frozen["requested_arms"]:
            cells = [cell(eq, arm, "Turn2+", metric) for metric in ("Prior_MRR@5", "MRR@5", "Answer_Token_F1")]
            text.append(f"| {arm} | " + " | ".join(cells) + " |")
        win = frozen["winner"]
        mrr = eq[win, "Turn2+", "Prior_MRR@5"]
        f1 = eq[win, "Turn2+", "Answer_Token_F1"]
        replicated = mrr[3] >= 1 and f1[3] >= -.25
        text += ["", f"入选臂在 E 的点估计{'重现' if replicated else '未重现'}开发集双门槛。"
                 f"先验 MRR@5 的配对区间为 [{signed(mrr[4])}, {signed(mrr[5])}] pp，"
                 f"答案 F1 的配对区间为 [{signed(f1[4])}, {signed(f1[5])}] pp。",
                 "E 省略单独表征臂，因此 E 无法独立估计完整 2×2 交互效应。"]
    text += ["", "评分区间来自 10,000 次对话级配对 bootstrap。各次抽样对全部实验臂使用同一组对话，"
             "按所选层内的轮数加权。区间无多重比较校正。运行效率按真实批次墙钟时间分摊到全部自然轮。"
             "正式运行中的 hook_overhead_ms 为钩子 GPU 事件区间，配对墙钟开销以 hook_parity.json 为准。"
             "rerank_ms 计重排前向调用，重排提示组装与分数合并纳入 retrieval_state_ms。",
             ""]
    if (HERE/"observed_contention.json").exists():
        text += ["dev64 对照臂启动后，GPU 1 曾观察到另一进程占用 10,108 MiB。"
                 "该时段可能影响对照的墙钟时间。段落信念单臂在 GPU 1 通过启动门槛后，因随后有其他进程使用显存而出现 OOM，"
                 "恢复运行使用同一配置。自适应臂与完整双层臂均在 GPU 2 运行，"
                 "效率对照以这两个臂的同设备实测为主。", ""]
    path = HERE / "v2_report_zh.md"
    temp = path.with_suffix(".partial")
    temp.write_text("\n".join(text), encoding="utf8")
    temp.replace(path)


def main(phase):
    hook = reference.load(HERE/"hook_parity.json")
    assert hook["passed"]
    dev = grade("dev", list(ARMS))
    frozen = decision(dev[0], dev[2])
    path = HERE/"stage2_decision.json"
    if path.exists():
        assert reference.load(path) == frozen
    else:
        write_json(path, frozen)
    print("stage2", frozen["triggered"], frozen["winner"], frozen["candidates"], flush=True)
    if phase == "dev" and frozen["triggered"]:
        return
    e = grade("E", frozen["requested_arms"]) if frozen["triggered"] else None
    report(dev, e, frozen, hook)
    names = ["hook_parity.json", "dev64_summary.tsv", "dev64_diagnostics.tsv",
             "v2_report_zh.md", "stage2_decision.json"]
    contention_file = HERE/"observed_contention.json"
    contention = reference.load(contention_file) if contention_file.exists() else None
    if contention:
        names.append(contention_file.name)
    if e:
        names.extend(("E_summary.tsv", "E_diagnostics.tsv"))
    verification = dict(bootstrap_count=BOOTSTRAPS, bootstrap_seed=SEED, zero_nan_checks=True,
                        arm0_round1_exact=dev[2]["arm0_round1_exact"],
                        round1_baseline_sha256=sha256(SCREEN/"arm0_baseline.jsonl"),
                        dev64=dev[2], E=e[2] if e else None,
                        stage2_triggered=frozen["triggered"], stage2_winner=frozen["winner"],
                        hook_parity=True, independent_teacher_forced_parity=hook["independent_teacher_forced_passed"],
                        observed_gpu_contention=contention,
                        model=verify_model_weights(),
                        annotation_sha256={"MultiDoc2Dial_archive": sha256(reference.ARCHIVE),
                                           "dev64_grade": sha256(reference.GRADE),
                                           **({"E_reserved": sha256(MODEL.parent/"e_reserved.jsonl")} if e else {})},
                        sha256={name: sha256(HERE/name) for name in names},
                        grader_sha256=sha256(HERE/"grade_v2.py"))
    write_json(HERE/"verification.json", verification)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "final"))
    main(parser.parse_args().phase)
