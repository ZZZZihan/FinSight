"""混合检索:BM25(jieba 中文分词)+ 语义向量(nomic/Chroma),RRF 融合排序。

RRF(倒数排名融合)只用名次、不用原始分,免去 BM25 与余弦相似度的量纲归一化,
是工业界常用的稳健融合法 —— 也是面试可讲的细节。
"""
import jieba
from rank_bm25 import BM25Okapi

from .embed import embed


def _tok(s: str) -> list[str]:
    return [w for w in jieba.lcut(s) if w.strip()]


class HybridRetriever:
    def __init__(self, kb):
        self.kb = kb
        self.ids, self.docs, self.metas = kb.all_chunks()
        self._pos = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = BM25Okapi([_tok(d) for d in self.docs]) if self.docs else None

    def retrieve(self, query: str, k: int = 4, rrf_k: int = 60) -> list[dict]:
        if not self.docs:
            return []
        pool = min(k * 3, len(self.docs))
        # 语义路:用我们自算的 query 向量查 Chroma
        sem = self.kb.col.query(query_embeddings=embed([query]), n_results=pool)
        sem_ids = sem["ids"][0]
        # 词法路:BM25 取分数前 pool
        scores = self.bm25.get_scores(_tok(query))
        bm_ids = [self.ids[i] for i in
                  sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)[:pool]]
        # RRF 融合
        fused: dict[str, float] = {}
        for rank, cid in enumerate(sem_ids):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, cid in enumerate(bm_ids):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [{"id": cid, "text": self.docs[self._pos[cid]],
                 "meta": self.metas[self._pos[cid]], "score": round(fused[cid], 5)}
                for cid in top]

    def context(self, query: str, k: int = 4) -> str:
        """把检索结果拼成给 QA Agent 的 context 字符串。"""
        return "\n\n".join(f"[{h['meta'].get('doc_id')}] {h['text']}"
                           for h in self.retrieve(query, k))
