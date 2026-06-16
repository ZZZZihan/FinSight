"""Agent 层冒烟测试 / 演示。

运行:python -m agents.demo
依赖:本机 Ollama 已起,且有 qwen2.5:7b-instruct(见 agents/llm.py)。
"""
import json

from . import analyze
from .analysts import DOC_ANALYSTS

# 一段研报式正文(走文档分析流)
DOC = (
    "贵州茅台发布2025年三季报:前三季度实现营业收入1230亿元,同比增长16.3%,"
    "归母净利润608亿元,同比增长15.0%。公司同时公告拟回购不超过60亿元股份用于注销。"
    "市场分析认为高端白酒需求韧性较强,但当前估值已部分反映乐观预期。"
)

# 一个财经问题(走问答流)
QUESTION = "什么是市盈率(PE),它在估值里怎么用?"


def _show(title, obj):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    print(json.dumps(obj, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    print("Agent 层冒烟测试(本机 Ollama / qwen2.5:7b-instruct)")
    print(f"分析 Agent: {[a.label for a in DOC_ANALYSTS]} + 问答 + 路由")

    _show("① 文档分析流(研报正文)", analyze(DOC))
    _show("② 问答流(财经问题)", analyze(QUESTION))
