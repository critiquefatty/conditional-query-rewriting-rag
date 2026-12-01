"""Multi-turn retrieval over an explicitly fictional campus handbook. No dependencies."""

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parent / "data" / "campus.json"
TOP_K = 5
METHODS = (
    ("current", "仅当前问题"),
    ("concat", "拼接全部历史"),
    ("rewrite", "常规问题重写"),
    ("selective", "选择性历史重写"),
)
INSUFFICIENT = "现有示例手册中没有足够证据回答这个问题。"
ASK_TOPIC = "请补充你想了解的校园事项，例如缓考、休学或复学。"
ASK_INTENT = "请具体说明想查的事项，例如办理流程、申请材料或提交期限。"


def clean(text):
    return unicodedata.normalize("NFKC", text).strip().lower()


def mentions(text, vocabulary):
    """Return values in mention order, resolving overlapping aliases by length."""
    spans = []
    for name, aliases in vocabulary.items():
        for word in aliases:
            for match in re.finditer(re.escape(word), text):
                spans.append((match.start(), -len(word), match.end(), name))
    result = []
    end = -1
    for start, _, stop, name in sorted(spans):
        if start >= end:
            result.append(name)
            end = stop
    return result


def first_intent(text, intents):
    found = mentions(text, intents)
    # A missed deadline or a status check is more specific than "怎么办/在哪里".
    for special in ("逾期", "进度"):
        if special in found:
            return special
    for value in found:
        if value not in ("流程", "条件"):
            return value
    return found[0] if found else None


def is_elliptical(text, handbook):
    reduced = clean(text)
    for aliases in handbook["topics"].values():
        for alias in sorted(aliases, key=len, reverse=True):
            reduced = reduced.replace(alias, "")
    for aliases in handbook["conditions"].values():
        for alias in aliases:
            reduced = reduced.replace(alias, "")
    reduced = re.sub(
        r"还是|那如果|如果是|如果|我想问一下|我想了解|想问问|告诉我|请问|想问|想了解|"
        r"刚才的|之前的|前面的|第一个|前一个|上一个|回到刚才|回到|说回|换成|改成|换作|"
        r"一样吗|也一样|也是|这个情况|这种情况|这件事|那件事|这个|那个|这项|那项|"
        r"问题|事项|怎么办|的话|又|也|和|再|那|这|呢|啊|吧|呀|么|吗|的|是|[\W_]",
        "", reduced,
    )
    return not reduced


def has_omitted_subject(question, handbook):
    """Recognize subject-free follow-ups without treating any new noun as an ellipsis."""
    text = clean(question)
    if is_elliptical(text, handbook):
        return True
    for aliases in list(handbook["intents"].values()) + list(handbook["conditions"].values()):
        for alias in sorted(aliases, key=len, reverse=True):
            text = text.replace(alias, "")
    text = re.sub(
        r"同样|这些|这个|那个|这件事|这种情况|这项|的话|手续|申请|办理|提交|提供|准备|"
        r"请问|麻烦|一下|想问问|想问|想知道|查看|还要|还得|是否|需要|要带|要交|要等|"
        r"回到|说回|第一个|前一个|上一个|问题|事项|什么|还有|哪些|多少|大概|大约|时候|时间|最晚|进行|"
        r"要|交|能|我|在|去|那|有|这|它|呢|呀|啊|是|的|吗|也|还|得|可|及|和|[\W_]",
        "", text,
    )
    return not text


def slots(text, handbook):
    text = clean(text)
    topics = mentions(text, handbook["topics"])
    conditions = mentions(text, handbook["conditions"])
    return {
        "topic": topics[-1] if topics else None,
        "intent": first_intent(text, handbook["intents"]),
        "condition": conditions[-1] if conditions else None,
    }


def to_query(fields, original):
    if not fields["topic"] or not fields["intent"]:
        return original
    condition = fields["condition"] or ""
    form = {
        "流程": "如何办理？", "材料": "需要提交哪些材料？",
        "时限": "办理时限是多久？", "地点": "在哪里办理？",
        "进度": "如何查询办理进度？", "费用": "费用是多少？",
        "条件": "需要满足哪些条件？", "逾期": "错过截止时间怎么办？",
        "次数": "最多可以办理几次？",
    }
    return condition + fields["topic"] + form[fields["intent"]]


def resolve_turn(question, previous, handbook):
    """Resolve user references, keeping the original turn of each inherited field."""
    turn = len(previous) + 1
    explicit = slots(question, handbook)
    fields = dict(explicit)
    origins = {key: turn if value else None for key, value in explicit.items()}
    last = previous[-1] if previous else None
    reference = last
    if last and any(word in question for word in ("第一个", "最早", "最开始", "最初")):
        reference = next((row for row in previous if row["fields"]["topic"]), last)
    elif last and any(word in question for word in ("前一个", "上一个")):
        reference = next(
            (row for row in reversed(previous) if row["fields"]["topic"] != last["fields"]["topic"]),
            last,
        )
    if not fields["topic"] and reference and has_omitted_subject(question, handbook):
        fields["topic"] = reference["fields"]["topic"]
        origins["topic"] = reference["origins"]["topic"]
    if not fields["intent"] and is_elliptical(question, handbook):
        if reference:
            fields["intent"] = reference["fields"]["intent"]
            origins["intent"] = reference["origins"]["intent"]
        if not fields["intent"] and fields["topic"]:
            fields["intent"] = "流程"
    if fields["topic"] and not fields["condition"]:
        for row in reversed(previous):
            if row["fields"]["topic"] == fields["topic"]:
                fields["condition"] = row["fields"]["condition"]
                origins["condition"] = row["origins"]["condition"]
                break
    return {"explicit": explicit, "fields": fields, "origins": origins}


def local_rewrites(question, history, handbook):
    # Prior answers can mention other services and conditional cases in passing.
    # Track user-stated goals in each turn to avoid treating these as user choices.
    states = []
    for record in history:
        states.append(resolve_turn(record["question"], states, handbook))
    resolved = resolve_turn(question, states, handbook)
    elliptical = is_elliptical(question, handbook)
    generic = dict(resolved["explicit"])
    # The conventional completion baseline takes the latest explicit mention
    # of each missing field, irrespective of which topic a qualifier belongs to.
    for name in ("topic", "intent", "condition"):
        if generic[name] or (name == "intent" and not elliptical):
            continue
        generic[name] = next(
            (row["explicit"][name] for row in reversed(states) if row["explicit"][name]),
            None,
        )
    if generic["topic"] and not generic["intent"] and elliptical:
        generic["intent"] = "流程"

    selected = resolved["fields"]
    cited = defaultdict(list)
    if selected["topic"] and selected["intent"]:
        names = {"topic": "事项", "intent": "提问意图", "condition": "限定"}
        for key, origin in resolved["origins"].items():
            if origin is not None and origin <= len(states):
                cited[origin].append(f"{names[key]}“{selected[key]}”")
    traces = [{"turn": turn, "detail": "、".join(reasons)} for turn, reasons in sorted(cited.items())]
    return to_query(generic, question), to_query(selected, question), traces


def terms(text, handbook):
    normalized = clean(text)
    tokens = []
    for run in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", normalized):
        if run.isascii() or len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    for group in ("topics", "intents", "conditions"):
        for name in mentions(normalized, handbook[group]):
            tokens.extend(["@" + name] * 2)
    return tokens


@lru_cache(maxsize=1)
def index():
    with DATA_PATH.open(encoding="utf-8") as resource:
        handbook = json.load(resource)
    documents = handbook["documents"]
    postings = defaultdict(list)
    lengths = []
    for position, doc in enumerate(documents):
        # Index titles more heavily and index editorial section labels as metadata.
        document_terms = terms(doc["title"], handbook) * 3 + terms(doc["text"], handbook)
        for key in ("topic", "intent", "condition"):
            if key in doc:
                document_terms.extend(["@" + doc[key]] * 4)
        counts = Counter(document_terms)
        lengths.append(len(document_terms))
        for term, count in counts.items():
            postings[term].append((position, count))
    return handbook, postings, lengths, sum(lengths) / len(documents)


def retrieve(query):
    handbook, postings, lengths, average_length = index()
    scores = defaultdict(float)
    for term, frequency in Counter(terms(query, handbook)).items():
        matches = postings.get(term, ())
        if not matches:
            continue
        inverse_frequency = math.log1p((len(lengths) - len(matches) + .5) / (len(matches) + .5))
        weight = (1 + math.log(frequency)) * (3 if term.startswith("@") else 1)
        for position, count in matches:
            normalizer = 1.2 * (.25 + .75 * lengths[position] / average_length)
            scores[position] += weight * inverse_frequency * count * 2.2 / (count + normalizer)
    ranked = sorted(scores, key=lambda position: (-scores[position], position))[:TOP_K]
    hits = []
    for position in ranked:
        doc = handbook["documents"][position]
        hits.append({
            **doc, "score": round(scores[position], 3),
            "source": handbook["name"] + " · " + doc["id"],
        })
    return hits


def history_lines(history):
    return "\n".join(
        f"第{i}轮 用户：{record['question']}\n第{i}轮 助手：{record.get('answer', '')}"
        for i, record in enumerate(history, start=1)
    )


def model_json(model, prompt):
    raw = model(prompt).strip()
    # Accept standard fenced JSON and Qwen's optional reasoning block.
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    begin = raw.find("{")
    if begin < 0:
        raise ValueError("模型没有返回 JSON 对象。")
    value, _ = json.JSONDecoder().raw_decode(raw[begin:])
    if not isinstance(value, dict):
        raise ValueError("模型输出须为 JSON 对象。")
    return value


def model_rewrite(model, question, context):
    if not context:
        return question
    prompt = (
        "把省略了事项或查询内容的追问补全成一句可直接用于检索的问题。"
        "当前提问点名的新事项优先，保留用户仍在追问的内容。只返回包含 query 字段的 JSON。"
        '\n例一：历史“校园卡如何补办？”、追问“费用呢？”输出 {"query":"校园卡补办需要多少费用？"}。'
        '\n例二：历史“打印成绩单在哪里办？”、追问“那借书呢？”输出 {"query":"借书在哪里办理？"}。'
        "\n请处理下面的实际输入。\n历史信息：" + context + "\n追问：" + question
    )
    query = model_json(model, prompt).get("query")
    if not isinstance(query, str) or not 0 < len(query.strip()) <= 500:
        raise ValueError("模型没有返回有效的改写问题。")
    return query.strip()


def offline_answer(question, query, hits, handbook):
    observed = slots(question, handbook)
    given = slots(query, handbook)
    # Every arm uses exactly the same reader, with the same evidence order.
    # The current question has priority over historical words in a concatenated query.
    topic = observed["topic"] or given["topic"]
    intent = observed["intent"] or given["intent"]
    condition = observed["condition"] or given["condition"]
    if not topic:
        return (ASK_TOPIC if observed["intent"] and has_omitted_subject(question, handbook) else INSUFFICIENT), None
    if not observed["topic"] and not has_omitted_subject(question, handbook):
        return INSUFFICIENT, None
    if not observed["intent"] and not is_elliptical(question, handbook):
        return INSUFFICIENT, None
    if not hits:
        return INSUFFICIENT, None
    if not intent:
        if not observed["topic"]:
            return ASK_INTENT, None
        intent = "流程"
    for doc in hits:
        if doc["topic"] != topic or doc["intent"] != intent:
            continue
        if doc.get("condition") and doc["condition"] != condition:
            continue
        if condition and intent == "材料" and condition not in doc["text"]:
            continue
        return doc["text"] + " [" + doc["id"] + "]", doc["id"]
    return INSUFFICIENT, None


def model_answer(model, question, evidence):
    prompt = (
        "用给定的校园手册原文回答问题。保留原文中的条件和必要步骤，简洁作答。"
        '只输出 JSON 对象 {"answer":"中文回答"}，引用编号由程序添加。'
        "\n问题：" + question + "\n原文标题：" + evidence["title"]
        + "\n原文：" + evidence["text"]
    )
    answer = model_json(model, prompt).get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("模型没有返回有效回答。")
    return answer.strip() + " [" + evidence["id"] + "]"


def run_turn(question, history, model=None):
    """Compare four queries on one shared BM25 index. model(prompt) returns text."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("请输入问题。")
    question = question.strip()
    handbook = index()[0]
    all_history = [{"turn": i, "detail": "完整问答"} for i in range(1, len(history) + 1)]
    rewrite, selected_question, selected = local_rewrites(question, history, handbook)
    selective = selected_question
    selective_note = ""
    if model is not None:
        rewrite = model_rewrite(model, question, history_lines(history))
        selected_history = "\n".join(f"第{item['turn']}轮：{item['detail']}" for item in selected)
        selective = model_rewrite(model, question, selected_history)
        if selected:
            expected = slots(selected_question, handbook)
            proposed = slots(selective, handbook)
            if any(proposed[key] != value for key, value in expected.items()):
                selective = selected_question
                selective_note = "模型改写与选中的字段不一致，已用这些字段直接组成检索问题。"
    concat = "\n".join(
        [line for record in history for line in (record["question"], record.get("answer", "")) if line]
        + [question]
    )
    alternatives = ((question, []), (concat, all_history), (rewrite, all_history), (selective, selected))
    results = []
    answer_cache = {}
    for (identifier, label), (query, traces) in zip(METHODS, alternatives):
        hits = retrieve(query)
        # Give every reader the same resolved user question. The only evidence it
        # can use is a passage actually present in this method's own top K.
        answer, source = offline_answer(question, selected_question, hits, handbook)
        if model is not None and source:
            if source not in answer_cache:
                evidence = next(doc for doc in hits if doc["id"] == source)
                answer_cache[source] = model_answer(model, selected_question, evidence)
            answer = answer_cache[source]
        results.append({
            "id": identifier, "label": label, "query": query, "history_used": traces,
            "hits": hits, "answer": answer, "answer_source": source,
            "rewrite_note": selective_note if identifier == "selective" else "",
        })
    return {
        "question": question, "answer": results[-1]["answer"], "methods": results,
        "mode": "model" if model is not None else "offline",
    }
