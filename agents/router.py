"""意图路由 Agent —— 决定输入走"文档分析流"还是"问答流"。

- doc_analysis:输入是一段研报/新闻/公告正文,需要事件/情感/摘要/主题分析
- qa:输入是一个具体财经问题,需要(RAG)回答
"""
from .base import extract_json
from .llm import chat

ROUTER_SYSTEM = (
    "你是金融分析系统的意图路由器。判断用户输入属于哪一类:\n"
    "- doc_analysis:一段研报/新闻/公告/财报正文,需要做事件、情感、摘要、主题分析\n"
    "- qa:一个具体的财经问题,需要直接回答\n"
    "只输出 JSON,格式:"
    '{"intent": "doc_analysis|qa", "reason": "一句话理由"}。'
)


def route(text: str) -> dict:
    """返回 {"intent": "doc_analysis"|"qa", "reason": ...}。解析失败兜底为 qa。"""
    raw = chat(ROUTER_SYSTEM, text, json_mode=True)
    try:
        out = extract_json(raw)
        intent = out.get("intent", "qa")
        if intent not in ("doc_analysis", "qa"):
            intent = "qa"
        return {"intent": intent, "reason": out.get("reason", "")}
    except (ValueError, IndexError):
        return {"intent": "qa", "reason": "路由解析失败,兜底走问答流"}
