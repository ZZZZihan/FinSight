"""文本向量化 —— 复用本机 Ollama 的 nomic-embed-text(768维),零额外依赖。

与 agents/llm.py 同理:把"怎么算向量"收敛到一处。要换 BGE-base-zh 等模型时只改这里。
"""
import os

import requests

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
# bge-m3:多语种、中文检索 SOTA(1024维),对齐 PLAN 的 BGE 选型。
# 想退回英文向的 nomic-embed-text 只需 export FINSIGHT_EMBED_MODEL=nomic-embed-text
EMBED_MODEL = os.getenv("FINSIGHT_EMBED_MODEL", "bge-m3")


def embed(texts: list[str], timeout: int = 60) -> list[list[float]]:
    """list[str] -> list[向量]。逐条调用(知识库规模小,够用)。"""
    out = []
    for t in texts:
        r = requests.post(OLLAMA_EMBED_URL,
                          json={"model": EMBED_MODEL, "prompt": t}, timeout=timeout)
        r.raise_for_status()
        out.append(r.json()["embedding"])
    return out
