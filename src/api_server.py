"""
RAG HTTP 压测接口
================
把原本命令行交互的 RAG 检索/问答能力封装成 HTTP API，方便 JMeter 进行压力测试。

默认只暴露检索接口（不调用 LLM，避免压测时产生高额费用）。
若需要压测完整 LLM 链路但不想调用真实大模型：
  - 设置 RAG_API_MOCK_LLM=true，/rag/ask 会返回固定字符串，只测 RAG 自身链路
  - 或调用 /rag/ask_mock
若确实需要真实 LLM，请设置 RAG_API_ENABLE_LLM=true。

启动方式（推荐 waitress，支持并发）：
    pip install -r jmeter/requirements-api.txt
    python src/api_server.py

访问示例：
    curl -X POST http://127.0.0.1:5000/rag/query \
         -H "Content-Type: application/json" \
         -d '{"question": "什么是幂等性测试"}'
"""

import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("HF_ENDPOINT", os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))

# 把 src 加入路径，确保能导入 query_rag / rag_with_llm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify

from query_rag import collection, build_prompt, story_to_json
from rag_with_llm import ask_llm

app = Flask(__name__)

# 从环境变量读取配置
TOP_K = int(os.environ.get("TOP_K", "2"))
ENABLE_LLM = os.environ.get("RAG_API_ENABLE_LLM", "false").lower() == "true"
# 把 /rag/ask 的 LLM 调用也 Mock 掉（返回固定字符串），只测 RAG 自身链路
MOCK_LLM = os.environ.get("RAG_API_MOCK_LLM", "false").lower() == "true"


def _mock_answer(question: str):
    """Mock LLM：返回固定字符串，可模拟 LLM 延迟。"""
    delay_ms = int(os.environ.get("MOCK_LLM_DELAY_MS", "0"))
    if delay_ms > 0:
        time.sleep(delay_ms / 1000)
    return f"【Mock LLM】已收到问题：{question}，返回固定回答。"


def _retrieve(question: str):
    """统一检索逻辑，返回文档、距离、上下文。"""
    results = collection.query(query_texts=[question], n_results=TOP_K)
    docs = results.get("documents", [[]])[0] or []
    distances = results.get("distances", [[]])[0] or []
    context = "\n---\n".join(docs) if docs else ""
    return docs, distances, context


@app.route("/health", methods=["GET"])
def health():
    """健康检查，JMeter 启动前可用于确认服务可用。"""
    return jsonify({
        "status": "ok",
        "llm_enabled": ENABLE_LLM,
        "llm_mocked": MOCK_LLM,
    })


@app.route("/rag/query", methods=["POST"])
def rag_query():
    """
    仅检索 + 生成 Prompt/JSON。
    请求体: {"question": "..."}
    响应: {question, documents, distances, prompt, json_output}
    """
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "缺少 question 字段"}), 400

    try:
        docs, distances, context = _retrieve(question)
        prompt = build_prompt(context, question) if context else ""
        json_output = story_to_json(question, context=context)
        return jsonify({
            "question": question,
            "documents": docs,
            "distances": distances,
            "prompt": prompt,
            "json_output": json_output,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/rag/ask", methods=["POST"])
def rag_ask():
    """
    检索 + LLM 回答。
    - 设置 RAG_API_MOCK_LLM=true：返回固定字符串，不调用外部 LLM（推荐压测）
    - 设置 RAG_API_ENABLE_LLM=true：调用真实 LLM
    - 两者都未设置：返回 503，避免误触真实 LLM
    """
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "缺少 question 字段"}), 400

    try:
        docs, distances, context = _retrieve(question)
        if not context:
            answer = "未检索到参考信息"
        elif MOCK_LLM:
            answer = _mock_answer(question)
        elif ENABLE_LLM:
            answer = ask_llm(question, context)
        else:
            return jsonify({
                "error": "LLM 未启用，请设置 RAG_API_ENABLE_LLM=true 或 "
                         "RAG_API_MOCK_LLM=true。"
            }), 503

        return jsonify({
            "question": question,
            "answer": answer,
            "context": context,
            "distances": distances,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/rag/ask_mock", methods=["POST"])
def rag_ask_mock():
    """
    检索 + 本地 Mock LLM 回答。
    用于模拟完整 RAG 链路但不调用外部服务，适合压测 RAG 本体。
    """
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "缺少 question 字段"}), 400

    try:
        docs, distances, context = _retrieve(question)
        return jsonify({
            "question": question,
            "answer": _mock_answer(question),
            "context": context,
            "distances": distances,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("RAG_API_PORT", "5000"))
    # 优先使用 waitress（生产级、支持多线程），否则回退到 Flask 开发服务器
    try:
        from waitress import serve
        print(f"[waitress] RAG 压测接口启动在 http://0.0.0.0:{port}")
        print(f"接口地址: /rag/query  /rag/ask  /rag/ask_mock  /health")
        serve(app, host="0.0.0.0", port=port, threads=16)
    except ImportError:
        print("[Flask] waitress 未安装，使用 Flask 开发服务器（仅用于调试，不适合高压测）。")
        print(f"启动在 http://0.0.0.0:{port}")
        app.run(host="0.0.0.0", port=port, threaded=True)
