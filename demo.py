"""Local comparison of four multi-turn RAG strategies. Run with python3 demo.py."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import rag_core


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
MODEL_NAME = "Qwen2.5-1.5B-Instruct-Q4_K_M"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/dataset": ("dataset.html", "text/html; charset=utf-8"),
    "/dataset/": ("dataset.html", "text/html; charset=utf-8"),
    "/dataset.js": ("dataset.js", "text/javascript; charset=utf-8"),
    "/dataset.css": ("dataset.css", "text/css; charset=utf-8"),
}
DATASET_RESULTS = ROOT / "data" / "multidoc_results.json"


def chat_client(base_url, model_name):
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if os.getenv("RAG_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["RAG_API_KEY"]

    @lru_cache(maxsize=96)
    def complete(prompt, evidence_count=None):
        payload = {
            "model": model_name, "messages": [
                {"role": "system", "content": "按用户指定的 JSON 格式输出，仅使用给定材料。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0, "max_tokens": 480, "response_format": {"type": "json_object"},
        }
        if evidence_count is not None:
            schema = {"type": "object", "properties": {
                "answer": {"type": "string"},
                "rank": {"type": "integer", "enum": list(range(evidence_count + 1))}},
                "required": ["answer", "rank"], "additionalProperties": False}
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "grounded_answer", "strict": True, "schema": schema}}
        request = Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
        try:
            with urlopen(request, timeout=100) as response:
                content = json.load(response)["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("模型返回了空内容。")
            return content
        except HTTPError as error:
            if evidence_count is not None and error.code in (400, 422):
                return complete(prompt)
            raise RuntimeError(f"模型服务返回 HTTP {error.code}。请检查模型名及服务配置。") from error
        except (OSError, URLError, KeyError, IndexError, TypeError, ValueError) as error:
            raise RuntimeError("未收到有效模型响应，请检查模型服务并重试。") from error

    return complete


def bundled_server():
    executable = shutil.which("llama-server")
    if executable:
        return executable
    return next((str(path) for path in sorted(RUNTIME.glob("llama-*/llama-server"))
                 if path.is_file()), None)


@contextmanager
def inference(args):
    weights = RUNTIME / "qwen.gguf"
    executable = bundled_server()
    if args.offline or not (args.base_url or (executable and weights.exists())):
        yield "offline", "规则改写 · 原文摘录", None
        return
    if args.base_url:
        yield "qwen", args.model, chat_client(args.base_url, args.model)
        return
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    with (RUNTIME / "llama.log").open("w", encoding="utf-8") as log:
        command = [executable, "-m", str(weights), "--alias", MODEL_NAME,
                   "--host", "127.0.0.1", "--port", str(port), "-c", "8192", "-np", "1"]
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 75
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with urlopen(base_url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (OSError, URLError):
                    time.sleep(.25)
            else:
                raise RuntimeError("本地模型未能启动，详见 .runtime/llama.log。快速模式可用 --offline。")
            yield "qwen", MODEL_NAME, chat_client(base_url + "/v1", MODEL_NAME)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def user_turn(payload):
    if not isinstance(payload, dict):
        raise ValueError("请求应是 JSON 对象。")
    question = payload.get("question")
    if not isinstance(question, str) or not (1 <= len(question.strip()) <= 400):
        raise ValueError("请输入 1 到 400 个字符的问题。")
    history = payload.get("history", [])
    if not isinstance(history, list) or len(history) > 24:
        raise ValueError("单次对话支持 25 轮，请开始新对话。")
    cleaned = []
    for item in history:
        if not isinstance(item, dict):
            raise ValueError("历史对话格式有误。")
        q, a = item.get("question"), item.get("answer")
        if not isinstance(q, str) or not 1 <= len(q.strip()) <= 400 or not isinstance(a, str) or len(a) > 1600:
            raise ValueError("历史对话中的问题或回答格式有误。")
        cleaned.append({"question": q.strip(), "answer": a.strip()})
    return question.strip(), cleaned


def dataset_answer(payload, results, complete, model_name):
    if not isinstance(payload, dict) or type(payload.get("turn_index")) is not int:
        raise ValueError("请指定数据集对话、轮次和检索方法。")
    dialogue = next((row for row in results["dialogues"] if row["id"] == payload.get("dialogue_id")), None)
    index = payload["turn_index"]
    if dialogue is None or not 0 <= index < len(dialogue["turns"]):
        raise ValueError("未找到所选对话或轮次。")
    turn = dialogue["turns"][index]
    method = next((row for row in turn["methods"] if row["id"] == payload.get("method_id")), None)
    if method is None:
        raise ValueError("未找到所选检索方法。")
    hits = method["hits"]
    missing = {"answer": "The retrieved passages do not provide enough information.",
               "sources": [], "model": model_name}
    if not hits:
        return missing
    history = turn.get("prior_history")
    if history is None:
        history = dialogue["turns"][:index]
    conversation = "\n".join(f"User: {item['question']}\nAgent: {item['answer']}" for item in history)
    evidence = "\n\n".join(f"[{rank}] {hit['title']}\n{hit['text'][:2000]}"
                           for rank, hit in enumerate(hits, 1))
    prompt = (
        "Answer the last user question in English using only the numbered retrieved passages. "
        "Use earlier conversation only to resolve references. Give one or two sentences and identify "
        "the single passage that best supports your answer. If the passages are insufficient, set rank to 0. "
        'Example output for insufficient evidence: {"answer":"Insufficient evidence.","rank":0}. '
        "If supported, place your answer and the supporting passage number in those same fields.\n"
        f"Earlier conversation:\n{conversation[-5500:]}\nLast user question: {turn['question']}\n"
        f"Retrieved passages:\n{evidence}"
    )
    try:
        response = rag_core.model_json(lambda text: complete(text, len(hits)), prompt)
    except ValueError as error:
        raise RuntimeError("模型返回的回答格式有误。") from error
    rank = response.get("rank")
    if isinstance(rank, str) and rank.strip().isdigit():
        rank = int(rank)
    if type(rank) is not int or not 0 <= rank <= len(hits):
        raise RuntimeError("模型未给出有效证据序号。")
    if rank == 0:
        return missing
    answer = response.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("模型返回的回答为空。")
    source = hits[rank - 1]
    return {"answer": answer.strip(), "sources": [{"rank": rank, "id": source["id"],
                                                  "title": source["title"]}], "model": model_name}


class DemoHandler(BaseHTTPRequestHandler):
    def reply(self, status, body, media="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/info":
            return self.reply(200, self.server.info)
        if path == "/api/benchmark":
            splits = {}
            for split in ("validation", "test"):
                filename = f"{split}_summary.json"
                summary = ROOT / "data" / "benchmark" / filename
                if not summary.is_file():
                    summary = ROOT / "results" / "reported" / "benchmark" / filename
                if summary.is_file():
                    splits[split] = json.loads(summary.read_bytes())
            return self.reply(200, {"splits": splits})
        if path == "/api/dataset":
            try:
                return self.reply(200, DATASET_RESULTS.read_bytes())
            except FileNotFoundError:
                return self.reply(503, {"error": "尚未生成验证集结果，请先运行 multidoc_eval.py。"})
        if path in ASSETS:
            filename, media = ASSETS[path]
            return self.reply(200, (ROOT / "web" / filename).read_bytes(), media)
        return self.reply(404, {"error": "未找到该资源。"})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/turn", "/api/dataset/answer"):
            return self.reply(404, {"error": "未找到该接口。"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "请发送 application/json。"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 200000:
                return self.reply(413, {"error": "请求体为空或过大。"})
            payload = json.loads(self.rfile.read(length))
            if path == "/api/dataset/answer":
                if self.server.complete is None:
                    return self.reply(503, {"error": "当前为离线规则模式。启用 Qwen 后可生成英文回答。"})
                if not DATASET_RESULTS.is_file():
                    return self.reply(503, {"error": "尚未生成验证集结果。"})
                results = json.loads(DATASET_RESULTS.read_bytes())
                try:
                    answer = dataset_answer(payload, results, self.server.complete, self.server.info["model"])
                except (RuntimeError, json.JSONDecodeError) as error:
                    return self.reply(502, {"error": str(error)})
                return self.reply(200, answer)
            question, history = user_turn(payload)
        except (ValueError, UnicodeError) as error:
            return self.reply(400, {"error": str(error)})
        try:
            result = rag_core.run_turn(question, history, self.server.complete)
        except (RuntimeError, ValueError) as error:
            return self.reply(502, {"error": str(error)})
        return self.reply(200, {**result, "engine": self.server.info["engine"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--offline", action="store_true", help="使用规则改写与原文摘录")
    parser.add_argument("--base-url", default=os.getenv("RAG_BASE_URL"),
                        help="兼容 chat/completions 的服务根地址，包含 /v1")
    parser.add_argument("--model", default=os.getenv("RAG_MODEL", MODEL_NAME))
    args = parser.parse_args()
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
            with inference(args) as (engine, name, complete):
                server.info = {"engine": engine, "model": name, "top_k": rag_core.TOP_K,
                               "corpus_size": len(rag_core.index()[0]["documents"])}
                server.complete = complete
                print(f"http://127.0.0.1:{server.server_port}  ·  {name}", flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
