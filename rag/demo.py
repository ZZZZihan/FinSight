"""RAG 链路冒烟测试 + RAG→QA 集成演示。

运行:python -m rag.demo
依赖:本机 Ollama(nomic-embed-text + qwen2.5:7b-instruct)。
"""
import json

from agents.analysts import QA

from . import HybridRetriever, build_seed_kb

QUESTION = "市盈率和市净率有什么区别,分别适合什么场景?"


def main():
    print("RAG 链路冒烟测试(ChromaDB + nomic-embed + BM25/jieba,RRF 融合)")
    kb = build_seed_kb()
    print(f"知识库构建完成:{kb.count()} 个分块")

    retriever = HybridRetriever(kb)
    hits = retriever.retrieve(QUESTION, k=3)
    print(f"\n问题:{QUESTION}\n检索 Top-{len(hits)}(RRF 融合分):")
    for h in hits:
        print(f"  [{h['meta']['doc_id']}] score={h['score']}  {h['text'][:40]}...")

    # RAG → QA:把检索上下文注入问答 Agent
    ctx = retriever.context(QUESTION, k=3)
    print("\nQA Agent(注入检索上下文):")
    print(json.dumps(QA.run(QUESTION, context=ctx), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
