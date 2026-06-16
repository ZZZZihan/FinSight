"""FinSight Agent 层。

对外暴露:
- route(text)            意图路由
- AGENTS / DOC_ANALYSTS  Agent 实例
- analyze(text)          串行编排(路由 → 跑对应 Agent);Week3 由 LangGraph 并行化
"""
from .analysts import AGENTS, DOC_ANALYSTS, QA
from .router import route

__all__ = ["route", "AGENTS", "DOC_ANALYSTS", "QA", "analyze"]


def analyze(text: str, context: str | None = None) -> dict:
    """端到端跑一次:先路由,再按意图调用对应 Agent。

    文档分析流 → 顺序跑 4 个分析 Agent(此为 Week2 串行版,Week3 改 LangGraph 并行)。
    问答流     → 跑 QA Agent(context 可注入 RAG 检索结果,Week2 RAG 链路接好后传入)。
    """
    decision = route(text)
    if decision["intent"] == "doc_analysis":
        results = [a.run(text) for a in DOC_ANALYSTS]
        return {"intent": "doc_analysis", "router": decision, "analyses": results}
    return {"intent": "qa", "router": decision, "answer": QA.run(text, context=context)}
