"""5 个分析 Agent 的声明。

提示词与微调任务对齐(FinCUGE 事件抽取/情感3分类/摘要/分类关系 + BAAI 金融问答),
这样换上 LoRA 微调模型后能直接发挥训练效果。每个 Agent 都要求返回固定 JSON 结构。
"""
import os

from .base import Agent

# 微调模型:按 before/after 验收结论(training/EVAL_REPORT.md),结构化任务用微调,
# qa 退化故保留 base。实测微调在这些 JSON schema prompt 上合法率 12/12,无"对齐税"。
# 部署到托管端点时用 MODEL_FT 映射到端点上实际的模型名(没托管微调就设成与 base 同名)。
FT = os.getenv("MODEL_FT", "finsight-qwen")

EVENT = Agent(
    name="event", label="事件检测", model=FT,
    system=(
        "你是金融事件抽取专家。从给定的研报/新闻/公告文本中抽取关键金融事件。"
        "事件类型如:业绩预告、并购重组、监管处罚、股东增减持、融资、产品发布、风险警示等。"
        "只输出 JSON,格式:"
        '{"events": [{"type": "事件类型", "subject": "涉及主体(公司/机构)", "detail": "一句话说明"}]}。'
        "没有明确事件时 events 返回空数组。"
    ),
)

SENTIMENT = Agent(
    name="sentiment", label="情感分析", model=FT,
    system=(
        "你是金融情感分析专家。判断文本对相关标的/市场的整体情感倾向,"
        "只能是三类之一:积极、消极、中性。"
        "只输出 JSON,格式:"
        '{"sentiment": "积极|消极|中性", "reason": "判断依据,一句话"}。'
    ),
)

SUMMARY = Agent(
    name="summary", label="摘要生成", model=FT,
    system=(
        "你是金融摘要专家。为给定文本生成简洁、专业、保留关键数字的中文摘要。"
        "只输出 JSON,格式:"
        '{"summary": "150字以内摘要", "key_points": ["要点1", "要点2", "要点3"]}。'
    ),
)

TOPIC = Agent(
    name="topic", label="主题分解", model=FT,
    system=(
        "你是金融文本主题分解专家。识别文本所属行业、核心主题标签和关键实体。"
        "只输出 JSON,格式:"
        '{"industry": "所属行业", "topics": ["主题标签"], "entities": ["关键公司/机构/概念"]}。'
    ),
)

QA = Agent(
    name="qa", label="金融问答",
    system=(
        "你是专业的金融问答助手。基于问题(如提供【参考资料】则优先依据资料)给出准确、"
        "客观的回答,不编造数据,涉及投资建议时提示风险。"
        "只输出 JSON,格式:"
        '{"answer": "回答内容"}。'
    ),
)

# 文档分析流:对一段研报/新闻正文并行跑这 4 个(QA 走问答流,见 router)
DOC_ANALYSTS = [EVENT, SENTIMENT, SUMMARY, TOPIC]

# 按机器名索引,供编排层取用
AGENTS = {a.name: a for a in [EVENT, SENTIMENT, SUMMARY, TOPIC, QA]}
