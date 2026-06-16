"""LangGraph 编排冒烟测试。

    .venv/bin/python -m graph.demo

跑两条路径:文档分析(并行扇出 4 Agent → synthesis)、问答(qa 流)。
需要本机 Ollama 起着 finsight-qwen(分析流)与 qwen2.5:7b-instruct(qa/router)。
"""
import time

from graph import analyze


def main():
    doc = ("宁德时代发布新一代麒麟电池,能量密度提升13%,预计明年量产,"
           "公告当日股价大涨6%,机构普遍上调目标价。")
    t = time.time()
    r = analyze(doc)
    rep = r["report"]
    print(f"=== 文档分析流({time.time()-t:.1f}s)intent={r['intent']} ===")
    print("  events   :", rep["events"])
    print("  sentiment:", rep["sentiment"], "|", rep["sentiment_reason"])
    print("  summary  :", rep["summary"])
    print("  industry :", rep["industry"], "| topics:", rep["topics"])
    print("  failed   :", rep["failed"])
    assert r["intent"] == "doc_analysis" and not rep["failed"]

    t = time.time()
    r2 = analyze("普通投资者如何分散投资风险?")
    print(f"\n=== 问答流({time.time()-t:.1f}s)intent={r2['intent']} ===")
    print("  answer:", str(r2["answer"]["result"])[:120])
    assert r2["intent"] == "qa" and r2["answer"]["ok"]

    print("\n✓ 编排冒烟通过")


if __name__ == "__main__":
    main()
