"use strict";

const byId = (id) => document.getElementById(id);
const names = {
  current: "仅当前轮", concat: "历史拼接", rewrite: "常规改写", selective: "选择性改写"
};
const domains = {
  ssa: "社会保障", va: "退伍军人事务", dmv: "机动车事务", studentaid: "学生资助"
};
const state = {data: null, filter: "all", dialogue: 0, turn: 0, method: "selective"};
const generations = new Map();
const fullSplits = {validation: "验证集", test: "独立测试集"};
const strata = {first: "首个可评分轮", continued: "沿用证据文档", switched: "切换证据文档"};
const methodOrder = ["current", "concat", "rewrite", "recent2", "selective"];
let completedSplits = {};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function english(node) {
  node.lang = "en";
  return node;
}

function fold(title) {
  const details = el("details", "fold");
  details.append(el("summary", "", title));
  return details;
}

function methodName(item) {
  return names[item.id] || item.label || item.id;
}

function domainName(dialogue) {
  return domains[String(dialogue.domain).toLowerCase()] || dialogue.domain;
}

function setResultView() {
  const url = new URL(window.location.href);
  const pilot = url.hash === "#pilot" || (!url.hash && url.searchParams.has("dialog"));
  byId("pilot").hidden = !pilot;
  byId("full").hidden = pilot;
  byId("pilot-link").setAttribute("aria-current", String(pilot));
  byId("full-link").setAttribute("aria-current", String(!pilot));
}

function formatMetric(metric, value) {
  if (!Number.isFinite(value)) return "—";
  if (metric === "mean_history_tokens") return value.toFixed(1);
  if (metric === "mrr5") return value.toFixed(3);
  return (100 * value).toFixed(1) + "%";
}

function option(value, text) {
  const entry = el("option", "", text);
  entry.value = value;
  return entry;
}

function renderFullMetrics() {
  const split = byId("full-split").value;
  const summary = completedSplits[split];
  const [field, key] = byId("full-group").value.split("/");
  const group = key ? summary[field][key] : summary.all;
  const count = (value) => Number(value).toLocaleString("zh-CN");
  const pieces = [fullSplits[split] + "共 " + count(summary.dialogues) + " 段对话",
    "当前分组 " + count(group.turns) + " 个可评分轮次"];
  if (summary.model) pieces.push(summary.model);
  byId("full-sample").textContent = pieces.join(" · ");
  const keys = ["hit1", "hit5", "mrr5", "mean_history_tokens"];
  const rows = methodOrder.map((id) => {
    const stats = group.methods[id];
    const tr = el("tr");
    const title = el("th", "", id === "recent2" ? "最近两轮改写" : names[id]);
    title.scope = "row";
    tr.append(title);
    for (const k of keys) tr.append(el("td", "", formatMetric(k, stats?.[k])));
    return tr;
  });
  byId("full-metrics").replaceChildren(...rows);
}

function setFullGroups() {
  const summary = completedSplits[byId("full-split").value];
  const select = byId("full-group");
  const saved = select.value;
  select.replaceChildren(option("all", "全部轮次"));
  for (const [field, title, labels] of [
    ["by_stratum", "按证据文档", strata], ["by_domain", "按领域", domains]
  ]) {
    const grouping = el("optgroup");
    grouping.label = title;
    for (const [key, text] of Object.entries(labels)) {
      if (summary[field]?.[key]) grouping.append(option(field + "/" + key, text));
    }
    if (grouping.childElementCount) select.append(grouping);
  }
  if (Array.from(select.options).some((item) => item.value === saved)) select.value = saved;
  renderFullMetrics();
}

async function loadFullResults() {
  const button = byId("full-refresh");
  const status = byId("full-status");
  const select = byId("full-split");
  const saved = select.value;
  button.disabled = true;
  status.hidden = false;
  status.textContent = "正在读取已完成的评测…";
  try {
    const response = await fetch("/api/benchmark");
    if (!response.ok) throw new Error("全量评测接口暂不可用。");
    const data = await response.json();
    const available = Object.keys(fullSplits).filter((key) => data.splits?.[key]?.all?.methods);
    if (!available.length) {
      byId("full-data").hidden = true;
      status.textContent = "尚无已完成的全量评测。可先查看开发样例与对话。";
      return;
    }
    completedSplits = data.splits;
    select.replaceChildren(...available.map((key) => option(key, fullSplits[key])));
    select.value = available.includes(saved) ? saved : available[available.length - 1];
    setFullGroups();
    byId("full-data").hidden = false;
    status.hidden = true;
  } catch (error) {
    status.textContent = "无法读取最新评测结果，请稍后刷新。";
  } finally {
    button.disabled = false;
  }
}

function renderMetrics() {
  const d = state.data;
  const sample = d.validation_dialogue_count ? "从 " + d.validation_dialogue_count + " 段验证对话中抽取 " : "抽取 ";
  byId("sample-description").textContent = sample + d.dialogue_count + " 段，评测 " + d.turn_count + " 个有证据标注的用户轮次。";
  const documents = d.document_count ? d.document_count + " 份文档 / " : "";
  byId("model-description").textContent = documents + Number(d.corpus_size).toLocaleString("zh-CN") + " 个索引片段 · " + d.model;
  const best = Object.fromEntries(["hit1", "hit5", "mrr5"].map((key) =>
    [key, Math.max(...d.metrics.map((m) => Number(m[key])))]));
  byId("metrics").replaceChildren(...d.metrics.map((m) => {
    const row = el("tr");
    const name = el("th", "", methodName(m));
    name.scope = "row";
    row.append(name);
    for (const key of ["hit1", "hit5", "mrr5"]) {
      const x = m[key];
      const value = formatMetric(key, x);
      row.append(el("td", x === best[key] ? "best" : "", value));
    }
    return row;
  }));
}

function rankOf(turn, id) {
  return turn.methods.find((m) => m.id === id)?.rank || 6;
}

function matchesFilter(turn) {
  const selective = rankOf(turn, "selective");
  const regular = rankOf(turn, "rewrite");
  switch (state.filter) {
    case "improved": return selective < regular;
    case "worse": return selective > regular;
    case "miss": return selective > 5;
    default: return true;
  }
}

function populateMenu(keepTurn, writeLink = true) {
  const entries = state.data.dialogues.map((dialogue, index) => ({
    dialogue, index, turns: dialogue.turns.map((turn, i) => ({turn, i})).filter(({turn}) => matchesFilter(turn))
  })).filter((entry) => entry.turns.length);
  const select = byId("dialogue-select");
  select.replaceChildren(...entries.map(({dialogue, index, turns}) => {
    const opt = el("option", "", domainName(dialogue) + " · 对话 " + (index + 1) + "（" + turns.length + " 轮）");
    opt.value = String(index);
    return opt;
  }));
  select.disabled = !entries.length;
  byId("filter-count").textContent = entries.length + " 段对话 · " + entries.reduce((count, e) => count + e.turns.length, 0) + " 个匹配轮次";
  const menu = byId("turn-list");
  if (!entries.length) {
    state.dialogue = -1;
    state.turn = -1;
    menu.replaceChildren();
    byId("case").replaceChildren(el("p", "empty-state", "当前样本中没有符合该筛选条件的轮次。"));
    return;
  }
  const entry = entries.find((e) => e.index === state.dialogue) || entries[0];
  state.dialogue = entry.index;
  select.value = String(state.dialogue);
  if (!keepTurn || !entry.turns.some(({i}) => i === state.turn)) state.turn = entry.turns[0].i;
  menu.replaceChildren(...entry.turns.map(({turn, i}) => {
    const b = el("button", "turn-item");
    b.type = "button";
    b.append(el("span", "turn-number", String(turn.turn_number ?? i + 1).padStart(2, "0")),
      english(el("span", "turn-text", turn.question)));
    if (i === state.turn) b.setAttribute("aria-current", "step");
    b.addEventListener("click", () => {
      state.turn = i;
      menu.querySelector("[aria-current]")?.removeAttribute("aria-current");
      b.setAttribute("aria-current", "step");
      renderCase();
    });
    return b;
  }));
  renderCase(writeLink);
}

function previousDialogue(turn) {
  const history = turn.prior_history || [];
  if (!history.length) return null;
  const details = fold("前文对话（" + history.length + " 轮）");
  for (const h of history) {
    const block = el("div", "transcript-turn original");
    block.append(el("b", "", "第 " + h.turn + " 轮 · 用户"), english(el("p", "", h.question)));
    if (h.answer) block.append(el("b", "", "人工回答"), english(el("p", "", h.answer)));
    details.append(block);
  }
  return details;
}

function references(turn) {
  const d = fold("人工标注的支持原文（" + turn.gold.length + " 处）");
  for (const g of turn.gold) {
    const block = el("div", "gold-annotation original");
    block.append(english(el("b", "", g.title)), english(el("p", "", g.text)));
    d.append(block);
  }
  return d;
}

function evidenceText(hit, gold) {
  const p = english(el("p", "hit-text"));
  const text = hit.text || "";
  if (!hit.relevant) {
    p.textContent = text;
    return p;
  }
  const ranges = [];
  for (const g of gold) {
    if (g.id !== hit.id) continue;
    const phrase = (g.text || "").trim();
    if (!phrase) continue;
    // Only highlight text that occurs in the returned passage.
    const pos = text.indexOf(phrase);
    if (pos >= 0) ranges.push([pos, pos + phrase.length]);
  }
  let next = 0;
  for (const [start, end] of ranges.sort((a,b) => a[0] - b[0] || b[1] - a[1])) {
    if (start < next) continue;
    p.append(document.createTextNode(text.slice(next, start)), el("mark", "", text.slice(start, end)));
    next = end;
  }
  p.append(document.createTextNode(text.slice(next)));
  return p;
}

function evidenceList(method, turn) {
  const section = el("section", "data-evidence");
  const head = el("div", "evidence-head");
  head.append(el("h3", "section-label", "候选原文"), el("span", "evidence-meta", method.hits.length + " 个片段 · BM25 得分"));
  section.append(head);
  for (const [index, hit] of method.hits.entries()) {
    const row = el("details", hit.relevant ? "passage relevant" : "passage");
    const summary = el("summary");
    const title = english(el("span", "hit-title", hit.title || hit.id));
    if (hit.relevant) {
      title.append(el("span", "mark-label", "命中标注"));
    }
    summary.append(el("span", "rank", String(index + 1).padStart(2,"0")), title,
      el("span", "score", Number.isFinite(hit.score) ? hit.score.toFixed(2) : ""));
    row.open = index === (method.rank ? method.rank - 1 : 0);
    row.append(summary, evidenceText(hit, turn.gold));
    section.append(row);
  }
  return section;
}

function queryBlock(method) {
  const section = el("section", "query-block");
  section.append(el("h3", "section-label", "实际检索的 Query"), english(el("p", "query-text", method.query)));
  const history = method.history_used || [];
  if (history.length) {
    const d = fold((method.id === "selective" ? "选中的历史" : "输入历史") + " · " + history.map((h) => "第 " + h.turn + " 轮").join("、"));
    for (const h of history) d.append(el("p", "history-note", "第 " + h.turn + " 轮 · " + h.detail));
    section.append(d);
  } else {
    section.append(el("p", "history-note", "本轮查询没有使用历史。"));
  }
  return section;
}

async function requestAnswer(key, payload, render) {
  if (generations.get(key)?.pending) return;
  generations.set(key, {pending: true});
  render();
  try {
    const response = await fetch("/api/dataset/answer", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (!response.ok || typeof result.answer !== "string") throw new Error(result.error || "生成服务未返回有效回答。");
    generations.set(key, {result});
  } catch (error) {
    generations.set(key, {error: error.message || "无法连接生成服务。"});
  }
  render();
}

function generationBlock(dialogue, turnIndex, method) {
  const box = el("section", "data-answer");
  const key = JSON.stringify([dialogue.id, turnIndex, method.id]);
  const payload = {dialogue_id: dialogue.id, turn_index: turnIndex, method_id: method.id};
  const render = () => {
    const memo = generations.get(key);
    const content = el("div", "generated");
    content.setAttribute("aria-live","polite");
    const children = [];
    if (memo?.result) {
      const r = memo.result;
      children.push(el("h3", "section-label", "模型基于本组证据生成的回答"));
      content.append(english(el("p", "", r.answer)));
      const sources = (r.sources || []).map((s) => "#" + s.rank + " " + s.title);
      content.append(el("p","attribution",[r.model, sources.length ? "引用 " + sources.join(" · ") : "未引用候选片段"].filter(Boolean).join(" · ")));
    } else {
      const pending = !!memo?.pending;
      const b = el("button", "button", pending ? "正在生成回答…" : memo?.error ? "重试生成回答" : "用这组证据回答");
      b.type = "button";
      b.disabled = pending;
      b.addEventListener("click", () => requestAnswer(key, payload, () => {
        // Render only the panel currently displaying this exact answer.
        const active = document.querySelector("[data-generation]");
        if (active?.dataset.generation === key) active.refreshAnswer();
      }));
      children.push(b);
      if (memo?.error) content.append(el("p","attribution", "生成失败。" + memo.error));
    }
    box.replaceChildren(...children, content);
  };
  box.dataset.generation = key;
  box.refreshAnswer = render;
  render();
  return box;
}

function methodPanel(dialogue, turn) {
  const holder = el("section");
  const tabs = el("div", "method-tabs");
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", "查看四种方法的首条命中排名");
  const panel = el("div");
  panel.id = "method-details";
  panel.setAttribute("role", "tabpanel");
  panel.tabIndex = 0;
  const selected = turn.methods.find((m) => m.id === state.method) || turn.methods[0];
  function choose(id) {
    state.method = id;
    updateLink(dialogue);
    const fresh = methodPanel(dialogue, turn);
    holder.replaceWith(fresh);
    fresh.querySelector('[aria-selected="true"]').focus({preventScroll:true});
  }
  turn.methods.forEach((m,i) => {
    const b = el("button", "method-tab", methodName(m));
    b.type = "button";
    b.id = "method-" + m.id;
    b.setAttribute("role", "tab");
    b.setAttribute("aria-controls", panel.id);
    b.setAttribute("aria-selected", String(m === selected));
    b.tabIndex = m === selected ? 0 : -1;
    b.append(el("small", m.rank ? "hit-rank" : "", m.rank ? "第 " + m.rank + " 名命中" : "前五未命中"));
    b.addEventListener("click", () => choose(m.id));
    b.addEventListener("keydown", (e) => {
      const n = turn.methods.length;
      const next = {ArrowRight:(i+1)%n,ArrowLeft:(i+n-1)%n,Home:0,End:n-1}[e.key];
      if (next !== undefined) { e.preventDefault(); choose(turn.methods[next].id); }
    });
    tabs.append(b);
  });
  panel.setAttribute("aria-labelledby","method-" + selected.id);
  panel.append(queryBlock(selected), generationBlock(dialogue, state.turn, selected), evidenceList(selected, turn));
  holder.append(tabs, panel);
  return holder;
}

function updateLink(dialogue) {
  const url = new URL(window.location.href);
  url.searchParams.set("dialog", dialogue.id);
  url.searchParams.set("turn", String(state.turn + 1));
  if (state.method === "selective") url.searchParams.delete("method");
  else url.searchParams.set("method", state.method);
  window.history.replaceState(null, "", url);
}

function renderCase(writeLink = true) {
  const dialogue = state.data.dialogues[state.dialogue];
  const turn = dialogue.turns[state.turn];
  if (writeLink) updateLink(dialogue);
  const header = el("div", "case-head");
  header.append(el("p", "round-label", domainName(dialogue) + " · 对话 " + (state.dialogue + 1) + " · 第 " + (turn.turn_number ?? state.turn + 1) + " 轮"),
    english(el("h2", "", turn.question)));
  const original = el("div", "original");
  original.append(el("b", "", "数据集人工回答"), english(el("p", "", turn.answer)));
  const children = [header, original, references(turn)];
  const previous = previousDialogue(turn);
  if (previous) children.push(previous);
  children.push(methodPanel(dialogue, turn));
  byId("case").replaceChildren(...children);
}

byId("filter-select").addEventListener("change", (e) => { state.filter = e.target.value; populateMenu(true); });
byId("dialogue-select").addEventListener("change", (e) => { state.dialogue = Number(e.target.value); populateMenu(false); });

async function initialize() {
  const status = byId("status");
  status.textContent = "正在加载评测结果…";
  try {
    const response = await fetch("/api/dataset");
    const data = await response.json();
    if (!response.ok || !Array.isArray(data.metrics) || !data.dialogues?.length) throw new Error(data.error || "还没有可以展示的评测结果。");
    state.data = data;
    const query = new URL(window.location.href).searchParams;
    const index = data.dialogues.findIndex((d) => String(d.id) === query.get("dialog"));
    if (index >= 0) {
      state.dialogue = index;
      const turn = Number(query.get("turn")) - 1;
      if (Number.isInteger(turn) && turn >= 0 && turn < data.dialogues[index].turns.length) state.turn = turn;
      if (Object.hasOwn(names, query.get("method"))) state.method = query.get("method");
    }
    renderMetrics();
    populateMenu(true, index >= 0);
    status.hidden = true;
    byId("experiment").hidden = false;
  } catch (error) {
    status.replaceChildren(el("p", "", "评测结果尚未加载。" + error.message));
    const retry = el("button", "button", "重新加载");
    retry.type = "button";
    retry.addEventListener("click", initialize);
    status.append(retry);
  }
}
byId("full-refresh").addEventListener("click", loadFullResults);
byId("full-split").addEventListener("change", setFullGroups);
byId("full-group").addEventListener("change", renderFullMetrics);
window.addEventListener("hashchange", setResultView);
setResultView();
loadFullResults();
initialize();
