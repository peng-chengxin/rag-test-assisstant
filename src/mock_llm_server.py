"""
Mock LLM 服务
============
用于压测时替换真实 LLM，返回固定字符串，只测 RAG 自身链路。

支持以下接口：
- POST /v1/chat/completions          # OpenAI / DeepSeek / SiliconFlow / 智谱 v4 格式
- POST /api/paas/v4/chat/completions # 智谱兼容
- POST /api/v1/services/aigc/text-generation/generation  # 通义千问格式
- GET  /health

启动：
    python src/mock_llm_server.py

配合 rag_with_llm.py 使用（以 deepseek 为例）：
    LLM_PROVIDER=deepseek
    LLM_API_URL=http://127.0.0.1:5001/v1/chat/completions
    DEEPSEEK_API_KEY=fake-key
    python src/rag_with_llm.py
"""

import os
import time
from flask import Flask, request, jsonify

app = Flask(__name__)

PORT = int(os.environ.get("MOCK_LLM_PORT", "5001"))
FIXED_ANSWER = os.environ.get(
    "MOCK_LLM_ANSWER",
    "【Mock LLM】已收到请求并返回固定回答，用于压测 RAG 链路。"
)
DELAY_MS = int(os.environ.get("MOCK_LLM_DELAY_MS", "0"))


def _maybe_delay():
    delay_ms = int(request.args.get("delay_ms", DELAY_MS))
    if delay_ms > 0:
        time.sleep(delay_ms / 1000)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "mode": "mock_llm"})


@app.route("/v1/chat/completions", methods=["POST"])
@app.route("/api/paas/v4/chat/completions", methods=["POST"])
def openai_chat_completions():
    """OpenAI 兼容格式：{choices:[{message:{content}}]}"""
    _maybe_delay()
    return jsonify({
        "id": "mock-chatcmpl-001",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.json.get("model", "mock-model"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": FIXED_ANSWER},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


@app.route("/api/v1/services/aigc/text-generation/generation", methods=["POST"])
def tongyi_generation():
    """通义千问格式：{output:{text}}"""
    _maybe_delay()
    return jsonify({
        "output": {
            "text": FIXED_ANSWER,
            "finish_reason": "stop",
        },
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "request_id": "mock-req-001",
    })


if __name__ == "__main__":
    print(f"[Mock LLM] 启动在 http://0.0.0.0:{PORT}")
    print(f"固定回答: {FIXED_ANSWER}")
    print(f"默认延迟: {DELAY_MS}ms（可通过 MOCK_LLM_DELAY_MS 或 ?delay_ms= 调整）")
    # 使用多线程，支持并发压测
    app.run(host="0.0.0.0", port=PORT, threaded=True)
