"""Ollama 客户端 —— 所有 Agent 统一通过这里调模型。

设计意图:把"模型怎么调"收敛到一处。当前用本机 Ollama 的基座 qwen2.5:7b-instruct
做开发调试;微调后的 LoRA 模型上线时(merge→GGUF 导入 Ollama,或换推理服务),
只需改这里的 MODEL / OLLAMA_URL,上层 Agent 代码不动。
"""
import json

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b-instruct"


def chat(system: str, user: str, *, model: str | None = None, json_mode: bool = False,
         temperature: float = 0.2, timeout: int = 120) -> str:
    """单轮对话。json_mode=True 时让 Ollama 强制返回合法 JSON。

    model=None 时用默认 MODEL;按 agent 路由不同模型时由调用方传入(见验收结论)。
    """
    payload = {
        "model": model or MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    if json_mode:
        payload["format"] = "json"
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def chat_stream(system: str, user: str, *, model: str | None = None,
                temperature: float = 0.2, timeout: int = 120):
    """流式单轮对话,逐块 yield 文本(供 API 流式输出)。"""
    payload = {
        "model": model or MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": True,
        "options": {"temperature": temperature},
    }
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
