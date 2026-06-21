"""LLM 客户端 —— 所有 Agent 统一通过这里调模型。

两种后端,用环境变量 `LLM_BACKEND` 切换(默认 ollama):
- ollama:本机 Ollama 原生 `/api/chat`,开发/本地用。
- openai:OpenAI 兼容 `/v1/chat/completions`,部署(HF Spaces)指向托管 Qwen
  (阿里云百炼 / 自建 vLLM 等)。Ollama 自带 `/v1`,本地即可验证此路径。

模型名也用环境变量覆盖,部署时把 base/微调映射到托管端点上实际的模型:
- MODEL_BASE:默认 / QA / router 用的基座(本地 qwen2.5:7b-instruct)
- MODEL_FT:4 个分析 Agent 用的微调模型(见 agents/analysts.py)
"""
import json
import os

import requests

BACKEND = os.getenv("LLM_BACKEND", "ollama")                  # ollama | openai
MODEL = os.getenv("MODEL_BASE", "qwen2.5:7b-instruct")        # 默认基座

OLLAMA_URL = "http://localhost:11434/api/chat"
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")        # Ollama 不校验,占位即可


def _messages(system: str, user: str, history=None) -> list[dict]:
    """system + 可选多轮历史(list[{"role","content"}]) + 当前 user。"""
    return [{"role": "system", "content": system}, *(history or []),
            {"role": "user", "content": user}]


# ---------------- ollama 原生 ----------------
def _ollama_chat(system, user, model, json_mode, temperature, timeout, history) -> str:
    payload = {"model": model, "messages": _messages(system, user, history),
               "stream": False, "options": {"temperature": temperature}}
    if json_mode:
        payload["format"] = "json"
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def _ollama_stream(system, user, model, temperature, timeout, history):
    payload = {"model": model, "messages": _messages(system, user, history),
               "stream": True, "options": {"temperature": temperature}}
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            chunk = d.get("message", {}).get("content", "")
            if chunk:
                yield chunk
            if d.get("done"):
                break


# ---------------- OpenAI 兼容 ----------------
def _openai_payload(system, user, model, temperature, json_mode, stream, history):
    p = {"model": model, "messages": _messages(system, user, history),
         "temperature": temperature, "stream": stream}
    if json_mode:
        p["response_format"] = {"type": "json_object"}
    return p


def _openai_headers():
    return {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}


def _openai_chat(system, user, model, json_mode, temperature, timeout, history) -> str:
    r = requests.post(f"{OPENAI_BASE_URL}/chat/completions",
                      json=_openai_payload(system, user, model, temperature, json_mode, False, history),
                      headers=_openai_headers(), timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _openai_stream(system, user, model, temperature, timeout, history):
    with requests.post(f"{OPENAI_BASE_URL}/chat/completions",
                       json=_openai_payload(system, user, model, temperature, False, True, history),
                       headers=_openai_headers(), stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8") if isinstance(line, bytes) else line
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data.strip() == "[DONE]":
                break
            delta = json.loads(data)["choices"][0].get("delta", {})
            chunk = delta.get("content", "")
            if chunk:
                yield chunk


# ---------------- 对外:与原签名一致 ----------------
def chat(system: str, user: str, *, model: str | None = None, json_mode: bool = False,
         temperature: float = 0.2, timeout: int = 120, history=None) -> str:
    """单轮/多轮对话。history 给定时注入到 system 与 user 之间(多轮记忆)。
    json_mode=True 强制返回合法 JSON。model=None 用默认 MODEL。"""
    model = model or MODEL
    if BACKEND == "openai":
        return _openai_chat(system, user, model, json_mode, temperature, timeout, history)
    return _ollama_chat(system, user, model, json_mode, temperature, timeout, history)


def chat_stream(system: str, user: str, *, model: str | None = None,
                temperature: float = 0.2, timeout: int = 120, history=None):
    """流式单轮/多轮对话,逐块 yield 文本(供 API 流式输出)。"""
    model = model or MODEL
    if BACKEND == "openai":
        yield from _openai_stream(system, user, model, temperature, timeout, history)
    else:
        yield from _ollama_stream(system, user, model, temperature, timeout, history)
