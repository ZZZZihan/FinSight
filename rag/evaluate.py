"""RAG 链路评估 —— 复刻 Ragas 四指标,纯 requests + LLM-judge(对齐 training/evaluate.py 套路)。

为何不用 ragas 库:ragas 0.4 硬 import langchain 旧版的 ChatVertexAI,与本项目运行时
langgraph 1.2(langchain 1.3)冲突,降级会动到核心依赖。评估脚本不值得拆运行时,故按
ragas 指标定义自己实现,judge/embedding 都走本机模型。

四指标(口径对齐 Ragas):
  1) context_recall    —— 该问题的标准来源 doc 是否被检索到(top-k 命中率,确定性)
  2) context_precision —— 标准来源 doc 的排名质量(MRR:命中在第 r 位记 1/r)
  3) faithfulness      —— 回答是否被检索到的资料支撑(LLM-judge 0~1,防编造)
  4) answer_relevancy  —— 回答是否切题回应问题(LLM-judge 0~1)

用法:.venv/bin/python -m rag.evaluate [--judge qwen2.5:7b-instruct] [--k 3]
"""
import argparse
import json
import re

from agents.analysts import QA
from agents.llm import chat
from rag import HybridRetriever, build_seed_kb

# 评估集:覆盖种子语料 5 个概念(PE/PB/ROE/毛利率/现金流),每条标注标准来源 doc。
EVAL = [
    {"q": "市盈率是怎么计算的？", "doc": "PE", "gt": "市盈率=股价/每股收益(EPS)"},
    {"q": "市净率适合给哪些行业估值？", "doc": "PB", "gt": "银行、地产等重资产行业"},
    {"q": "PB 低于 1 说明什么？", "doc": "PB", "gt": "股价跌破每股净资产"},
    {"q": "净资产收益率衡量的是什么？", "doc": "ROE", "gt": "净利润/净资产,股东资金的盈利效率"},
    {"q": "杜邦分析把 ROE 拆成哪几项？", "doc": "ROE", "gt": "净利率 × 总资产周转率 × 权益乘数"},
    {"q": "为什么白酒、创新药行业毛利率高？", "doc": "毛利率", "gt": "存在品牌或技术壁垒"},
    {"q": "自由现金流怎么算？", "doc": "现金流", "gt": "自由现金流=经营现金流-资本开支"},
    {"q": "净利润高但经营现金流长期为负说明什么？", "doc": "现金流", "gt": "需警惕利润质量"},
]

# 域外控制组:答案不在种子语料里。预期 recall=0;若模型仍凭记忆作答,faithfulness 应偏低
# (答案无法被检索到的估值指标资料支撑)——用来证明指标能区分、不是一律给满分。
OOD = [
    {"q": "什么是量化宽松(QE)？"},
    {"q": "期权的 Delta 指标是什么意思？"},
    {"q": "美联储加息一般如何影响A股？"},
]


def _rate(judge, system, user) -> float:
    """让 judge 输出 0~1 分数,解析为 float(失败计 0)。"""
    raw = chat(system, user, model=judge, temperature=0)
    m = re.search(r"0?\.\d+|[01]", raw)
    return min(1.0, max(0.0, float(m.group()))) if m else 0.0


def faithfulness(judge, answer, context) -> float:
    return _rate(
        judge,
        "你是 RAG 评审。判断【回答】中的事实是否都能从【参考资料】得到支撑,"
        "用于检测编造。只输出 0~1 的小数:1=完全有据,0=明显脱离资料。不要解释。",
        f"【参考资料】\n{context}\n\n【回答】\n{answer}\n\n忠实度分(0~1):",
    )


def answer_relevancy(judge, question, answer) -> float:
    return _rate(
        judge,
        "你是问答评审。判断【回答】是否切题地回应了【问题】(不跑题、不答非所问)。"
        "只输出 0~1 的小数:1=完全切题,0=完全跑题。不要解释。",
        f"【问题】{question}\n\n【回答】{answer}\n\n切题度分(0~1):",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="qwen2.5:7b-instruct")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    retriever = HybridRetriever(build_seed_kb())
    rows, recall_hits, mrr_sum = [], 0, 0.0

    for item in EVAL:
        hits = retriever.retrieve(item["q"], k=args.k)
        doc_ids = [h["meta"].get("doc_id") for h in hits]
        context = "\n\n".join(f"[{h['meta'].get('doc_id')}] {h['text']}" for h in hits)

        hit = item["doc"] in doc_ids
        rank = doc_ids.index(item["doc"]) + 1 if hit else 0
        recall_hits += int(hit)
        mrr_sum += (1.0 / rank) if hit else 0.0

        ans = QA.run(item["q"], context=context)
        answer = ans.get("result", {}).get("answer", "") if ans.get("ok") else ""
        faith = faithfulness(args.judge, answer, context)
        relev = answer_relevancy(args.judge, item["q"], answer)

        rows.append({"q": item["q"], "expected_doc": item["doc"], "retrieved": doc_ids,
                     "hit": hit, "rank": rank, "faithfulness": round(faith, 3),
                     "answer_relevancy": round(relev, 3)})
        print(f"  {'✓' if hit else '✗'} r{rank or '-'}  "
              f"faith={faith:.2f} relev={relev:.2f}  {item['q']}")

    # 域外控制组:retrieve→answer→faithfulness,预期忠实度明显低于域内
    print("  -- 域外控制组(预期 faithfulness 偏低)--")
    ood_rows = []
    for item in OOD:
        hits = retriever.retrieve(item["q"], k=args.k)
        context = "\n\n".join(f"[{h['meta'].get('doc_id')}] {h['text']}" for h in hits)
        ans = QA.run(item["q"], context=context)
        answer = ans.get("result", {}).get("answer", "") if ans.get("ok") else ""
        faith = faithfulness(args.judge, answer, context)
        ood_rows.append({"q": item["q"], "retrieved": [h["meta"].get("doc_id") for h in hits],
                         "faithfulness": round(faith, 3)})
        print(f"  ✗ recall=0  faith={faith:.2f}  {item['q']}")

    # 编造探针:对已知错误答案打分,验证 judge 不是一律给满分
    halluc = faithfulness(args.judge, "市盈率等于股价乘以营业收入,数值越高代表越便宜。",
                          "[PE] 市盈率(PE)= 股价 / 每股收益(EPS)。")
    print(f"  -- 编造探针(预期≈0):faithfulness={halluc:.2f}")

    n = len(EVAL)
    summary = {
        "n": n, "k": args.k, "judge": args.judge,
        "context_recall": round(recall_hits / n, 4),
        "context_precision_mrr": round(mrr_sum / n, 4),
        "faithfulness": round(sum(r["faithfulness"] for r in rows) / n, 4),
        "answer_relevancy": round(sum(r["answer_relevancy"] for r in rows) / n, 4),
        "ood_faithfulness": round(sum(r["faithfulness"] for r in ood_rows) / len(ood_rows), 4),
        "halluc_probe_faithfulness": round(halluc, 4),
    }
    report = {"summary": summary, "rows": rows, "ood_rows": ood_rows}
    out = "rag/eval_report.json"
    json.dump(report, open(out, "w"), ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"RAG 评估(域内 n={n}, k={args.k}, judge={args.judge})")
    print("-" * 60)
    print(f"  context_recall        {summary['context_recall']:.3f}  (标准来源被检索到比例)")
    print(f"  context_precision_mrr {summary['context_precision_mrr']:.3f}  (来源排名 MRR)")
    print(f"  faithfulness          {summary['faithfulness']:.3f}  (回答有据,防编造)")
    print(f"  answer_relevancy      {summary['answer_relevancy']:.3f}  (回答切题)")
    print("-" * 60)
    print(f"  域外 faithfulness     {summary['ood_faithfulness']:.3f}  (应明显<域内→指标能区分)")
    print(f"  编造探针 faithfulness {summary['halluc_probe_faithfulness']:.3f}  (应≈0→judge 不是橡皮图章)")
    print("=" * 60)
    print(f"报告已存:{out}")


if __name__ == "__main__":
    main()
