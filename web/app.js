"use strict";

const samples = ["缓考怎么申请？", "需要交哪些材料？", "那休学呢？"];
const methodNames = {
  current: "仅当前轮",
  concat: "历史拼接",
  rewrite: "常规改写",
  selective: "选择性改写"
};
const ui = Object.fromEntries(
  ["engine", "engine-dot", "example", "turn-count", "reset", "turn-list", "question-form",
    "question", "question-label", "ask", "feedback", "corpus", "inspector"]
    .map((id) => [id, document.getElementById(id)])
);
const state = {
  turns: [],
  selected: 0,
  method: "selective",
  comparisonOpen: false,
  busy: false,
  engine: null,
  requestId: 0,
  controller: null
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function methodName(method) {
  return methodNames[method.id] || method.label || method.id;
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("服务返回了无法读取的响应。");
  }
  if (!response.ok) throw new Error(data.error || data.message || "服务请求失败，请重试。");
  return data;
}

function feedback(message, isError = false) {
  ui.feedback.textContent = message;
  ui.feedback.hidden = !message;
  ui.feedback.classList.toggle("error", isError);
}

function updateControls() {
  const full = state.turns.length >= 25;
  ui.ask.disabled = state.busy || full || !ui.question.value.trim();
  ui.question.disabled = full;
  ui.example.disabled = state.busy;
  const nextRound = state.turns.length + 1;
  ui["question-label"].textContent = full ? "已完成 25 轮，点击「新对话」继续" :
    state.turns.length ? "继续提问 · 第 " + nextRound + " 轮" : "输入问题";
  ui.question.placeholder = state.turns.length ? "针对这段对话追问…" : "例如：缓考怎么申请？";
}

function renderHistory() {
  ui["turn-count"].textContent = state.turns.length;
  const nodes = state.turns.map((turn, index) => {
    const item = element("button", "turn-item");
    item.type = "button";
    if (index === state.selected) item.setAttribute("aria-current", "step");
    item.setAttribute("aria-label", "第 " + (index + 1) + " 轮，" + turn.question);
    item.append(element("span", "turn-number", String(index + 1).padStart(2, "0")), element("span", "turn-text", turn.question));
    item.addEventListener("click", () => {
      state.selected = index;
      renderHistory();
      renderInspector();
      ui["turn-list"].children[index].focus({preventScroll: true});
    });
    return item;
  });
  if (!nodes.length) nodes.push(element("p", "turn-empty", "还没有提问。"));
  ui["turn-list"].replaceChildren(...nodes);
  updateControls();
}

function emptyView() {
  const box = element("div", "empty-view");
  box.append(element("h2", "", "哪些历史信息值得保留？"),
    element("p", "", "从“缓考怎么申请”问到“那休学呢”，观察系统怎样补全省略的信息，并在话题切换时找到新的依据。"));
  const sample = element("button", "button", "试试这段对话");
  sample.type = "button";
  sample.disabled = state.busy;
  sample.addEventListener("click", loadExample);
  box.append(sample);
  return box;
}

function queryView(method) {
  const section = element("section", "query-block");
  section.append(element("h3", "section-label", "实际检索的 Query"), element("p", "query-text", method.query));
  const history = element("div", "history-note");
  const used = Array.isArray(method.history_used) ? method.history_used : [];
  if (used.length) {
    const label = method.id === "selective" ? "继承自" : method.id === "rewrite" ? "改写输入（全部问答）" : "拼接输入";
    history.append(element("span", "", label));
    for (const source of used) {
      const item = element("span", "used-turn");
      item.append(element("b", "", "第 " + source.turn + " 轮"));
      if (source.detail) item.append(document.createTextNode(" · " + source.detail));
      history.append(item);
    }
  } else {
    history.textContent = "本次查询未引用历史。";
  }
  section.append(history);
  if (method.rewrite_note) section.append(element("p", "history-note", method.rewrite_note));
  return section;
}

function answerView(method) {
  const section = element("section", "answer-block");
  section.append(element("h3", "section-label", "依据证据的回答"), element("p", "answer-text", method.answer));
  return section;
}

function evidenceView(method) {
  const section = element("section", "evidence");
  const header = element("div", "evidence-head");
  const hits = method.hits || [];
  header.append(element("h3", "section-label", "检索证据"), element("span", "evidence-meta", hits.length + " 段 · 按检索得分排序"));
  section.append(header);
  hits.forEach((hit, index) => {
    const entry = element("details", "passage");
    const cited = Boolean(hit.id && hit.id === method.answer_source);
    entry.open = cited || index === 0;
    const summary = element("summary");
    const score = element("span", "score", Number.isFinite(hit.score) ? hit.score.toFixed(2) : "");
    score.setAttribute("aria-label", "检索得分 " + score.textContent);
    summary.append(element("span", "rank", String(index + 1).padStart(2, "0")), element("span", "hit-title", hit.title), score);
    const source = element("p", "hit-source", [cited && "回答引用", hit.source || hit.id].filter(Boolean).join(" · "));
    entry.append(summary, element("p", "hit-text", hit.text), source);
    section.append(entry);
  });
  if (!hits.length) section.append(element("p", "empty-hits", "没有找到相关片段。"));
  return section;
}

function comparisonView(methods) {
  const box = element("details", "comparison");
  box.open = state.comparisonOpen;
  const label = element("summary", "", "对照四种方法的 Query 和首条证据");
  const rows = element("dl");
  for (const method of methods) {
    const row = element("div", "compare-row");
    const value = element("dd", "", method.query);
    const first = method.hits?.[0];
    value.append(element("span", "compare-source", first ? "首条证据 · " + first.title : "没有找到相关片段"));
    row.append(element("dt", "", methodName(method)), value);
    rows.append(row);
  }
  box.addEventListener("toggle", () => {
    if (box.isConnected) state.comparisonOpen = box.open;
  });
  box.append(label, rows);
  return box;
}

function renderInspector() {
  const turn = state.turns[state.selected];
  if (!turn) {
    ui.inspector.replaceChildren(emptyView());
    return;
  }
  const methods = turn.methods;
  const chosen = methods.find((method) => method.id === state.method) || methods[0];
  const header = element("div", "inspector-head");
  const mode = turn.engine && turn.engine !== state.engine
    ? (turn.engine === "offline" ? " · 离线抽取" : " · 模型生成") : "";
  header.append(element("span", "round-label", "第 " + (state.selected + 1) + " 轮" + mode), element("h2", "", turn.question));
  const tabs = element("div", "method-tabs");
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", "检索方式");
  function select(id) {
    state.method = id;
    renderInspector();
    document.getElementById("tab-" + id).focus({preventScroll: true});
  }
  methods.forEach((method, index) => {
    const button = element("button", "method-tab", methodName(method));
    button.type = "button";
    button.id = "tab-" + method.id;
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(method === chosen));
    button.setAttribute("aria-controls", "method-detail");
    button.tabIndex = method === chosen ? 0 : -1;
    button.addEventListener("click", () => select(method.id));
    button.addEventListener("keydown", (event) => {
      let target;
      if (event.key === "ArrowRight") target = (index + 1) % methods.length;
      else if (event.key === "ArrowLeft") target = (index - 1 + methods.length) % methods.length;
      else if (event.key === "Home") target = 0;
      else if (event.key === "End") target = methods.length - 1;
      else return;
      event.preventDefault();
      select(methods[target].id);
    });
    tabs.append(button);
  });
  const panel = element("div");
  panel.id = "method-detail";
  panel.setAttribute("role", "tabpanel");
  panel.setAttribute("aria-labelledby", "tab-" + chosen.id);
  panel.tabIndex = 0;
  panel.append(queryView(chosen), answerView(chosen), evidenceView(chosen));
  ui.inspector.replaceChildren(header, tabs, comparisonView(methods), panel);
}

function begin() {
  state.controller?.abort();
  const id = ++state.requestId;
  state.controller = new AbortController();
  state.busy = true;
  updateControls();
  return {id, signal: state.controller.signal};
}

function end(id) {
  if (id !== state.requestId) return;
  state.controller = null;
  state.busy = false;
  updateControls();
  if (!state.turns.length) renderInspector();
}

async function addTurn(question, request) {
  const history = state.turns.map((turn) => ({question: turn.question, answer: turn.answer}));
  const result = await api("/api/turn", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({question, history}), signal: request.signal
  });
  if (request.id !== state.requestId) return false;
  if (!result.methods?.length) throw new Error("没有收到检索结果。");
  state.turns.push(result);
  state.selected = state.turns.length - 1;
  renderHistory();
  renderInspector();
  ui["turn-list"].scrollTop = ui["turn-list"].scrollHeight;
  return true;
}

async function loadExample() {
  if (state.busy) return;
  const request = begin();
  state.turns = [];
  state.selected = 0;
  state.method = "selective";
  state.comparisonOpen = false;
  ui.question.value = "";
  renderHistory();
  renderInspector();
  try {
    for (let i = 0; i < samples.length; i++) {
      feedback("正在运行示例，第 " + (i + 1) + " / " + samples.length + " 轮…");
      if (!await addTurn(samples[i], request)) return;
    }
    feedback("示例已完成，可以继续追问。");
  } catch (error) {
    if (request.id === state.requestId) feedback("示例运行失败。" + error.message, true);
  } finally {
    end(request.id);
  }
}

ui.example.addEventListener("click", loadExample);
ui.reset.addEventListener("click", () => {
  state.controller?.abort();
  state.requestId++;
  state.controller = null;
  state.busy = false;
  state.turns = [];
  state.selected = 0;
  state.method = "selective";
  state.comparisonOpen = false;
  ui.question.value = "";
  feedback("");
  renderHistory();
  renderInspector();
  ui.question.focus({preventScroll: true});
});

ui.question.addEventListener("input", updateControls);
ui.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!ui.ask.disabled) ui["question-form"].requestSubmit();
  }
});
ui["question-form"].addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = ui.question.value.trim();
  if (!question || state.busy) return;
  const request = begin();
  feedback("正在检索并生成四种方法的回答…");
  try {
    if (!await addTurn(question, request)) return;
    if (ui.question.value.trim() === question) ui.question.value = "";
    feedback("");
  } catch (error) {
    if (request.id === state.requestId) feedback("提问失败。" + error.message, true);
  } finally {
    end(request.id);
  }
});

async function initialize() {
  renderHistory();
  renderInspector();
  try {
    const info = await api("/api/info");
    state.engine = info.engine;
    const recognized = info.engine === "qwen" || info.engine === "offline";
    ui.engine.textContent = info.engine === "qwen" ? (info.model || "Qwen") :
      info.engine === "offline" ? "离线规则与原文抽取" : (info.model || "本地服务");
    ui["engine-dot"].classList.toggle("ready", recognized);
    if (Number.isInteger(info.corpus_size)) ui.corpus.textContent = info.corpus_size + " 个片段，仅用于教学演示。";
    if (recognized && state.requestId === 0 && !ui.question.value.trim()) await loadExample();
  } catch (error) {
    ui.engine.textContent = "服务连接失败";
    ui["engine-dot"].classList.add("error");
    if (!state.busy) feedback(error.message, true);
  }
}
initialize();
