"""FinSight RAG 层:知识库索引 + 混合检索。

对外暴露:
- KnowledgeBase     ChromaDB 知识库(分块+向量化+持久化)
- HybridRetriever   BM25 + 语义 RRF 融合检索
- build_seed_kb()   用种子语料重建知识库(demo / 首次初始化)
"""
from .indexer import KnowledgeBase, chunk_text, read_pdf
from .retriever import HybridRetriever
from .seed_corpus import SEED

__all__ = ["KnowledgeBase", "HybridRetriever", "chunk_text", "read_pdf", "build_seed_kb", "SEED"]


def build_seed_kb() -> KnowledgeBase:
    """清空并用种子语料重建知识库,返回 KnowledgeBase。"""
    kb = KnowledgeBase()
    kb.reset()
    for doc_id, text in SEED.items():
        kb.add(doc_id, text, meta={"source": "seed"})
    return kb
