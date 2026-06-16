"""知识库索引:文本 → 分块 → 向量化(nomic) → ChromaDB 持久化。

向量由我们用 nomic 自己算好后写入 Chroma(embeddings=...),不走 Chroma 默认 embedder,
这样 Chroma 只当向量库用,模型替换不受其约束。
"""
import re
from pathlib import Path

import chromadb

from .embed import embed

CHROMA_DIR = str(Path(__file__).parent / ".chroma")
COLLECTION = "finsight"


def chunk_text(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    """先按段落聚合到 size 上限,过长段落再按字数硬切(中文按字符)。"""
    text = re.sub(r"\n{2,}", "\n", text.strip())
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) <= size:
            buf = (buf + "\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            while len(p) > size:
                chunks.append(p[:size])
                p = p[size - overlap:]
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


class KnowledgeBase:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.col = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})

    def add(self, doc_id: str, text: str, meta: dict | None = None) -> int:
        chunks = chunk_text(text)
        ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
        metas = [{"doc_id": doc_id, "chunk": i, **(meta or {})} for i in range(len(chunks))]
        self.col.add(ids=ids, documents=chunks, embeddings=embed(chunks), metadatas=metas)
        return len(chunks)

    def count(self) -> int:
        return self.col.count()

    def all_chunks(self):
        got = self.col.get(include=["documents", "metadatas"])
        return got["ids"], got["documents"], got["metadatas"]

    def reset(self):
        """清空重建(demo/重新索引用)。"""
        self.client.delete_collection(COLLECTION)
        self.col = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})
