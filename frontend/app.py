"""FinSight Gradio 前端 —— 纯 HTTP 客户端,消费 FastAPI 接口层。

链路:Gradio → FastAPI(api/main.py)→ LangGraph → Models/RAG。
本文件不 import graph/agents/rag,只通过 requests 调后端,保持前后端分离
(便于 HF Spaces 部署)。后端地址用环境变量 FINSIGHT_API 覆盖。

启动:
    .venv/bin/uvicorn api.main:app --port 8000      # 先起后端(需本机 Ollama)
    .venv/bin/python frontend/app.py                # 再起本前端
"""
import os
import uuid

import gradio as gr
import requests

BASE_URL = os.environ.get("FINSIGHT_API", "http://localhost:8000")
TIMEOUT = 180

DEMO_REPORT = (
    "贵州茅台发布2023年业绩快报:全年实现营收1495亿元,同比增长18.0%,"
    "归母净利润747亿元,同比增长19.2%,业绩超市场预期。公司同时公告拟回购部分股份用于股权激励。"
)


def _post(path: str, payload: dict) -> dict:
    """统一 POST;后端不可达/非 200 时抛出可读消息(由各 handler 兜底成 UI 文本)。"""
    r = requests.post(f"{BASE_URL}{path}", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _backend_down() -> str:
    return f"⚠️ 后端未响应({BASE_URL})。请先启动:`.venv/bin/uvicorn api.main:app --port 8000`"


def _answer_text(ans) -> str:
    """QA 答案在 result 里是 {'answer': '...'};解析失败时可能为 None。统一取文本。"""
    if isinstance(ans, dict):
        return ans.get("answer") or "(无答案)"
    return ans or "(无答案)"


# ---------------- 顶栏:健康检查 ----------------
def health_md() -> str:
    try:
        h = requests.get(f"{BASE_URL}/health", timeout=10).json()
        m = h.get("models", {})
        return (f"🟢 **后端在线** · 知识库 **{h.get('kb_chunks', 0)}** 块 · "
                f"分析模型 `{m.get('analysts', '?')}` · 问答/路由 `{m.get('qa/router', '?')}`")
    except Exception:
        return _backend_down()


# ---------------- Tab1:研报分析 ----------------
def _render_report(rep: dict) -> str:
    lines = []
    events = rep.get("events") or []
    if events:
        lines.append("### 📌 关键事件")
        lines.append("| 类型 | 主体 | 说明 |\n|---|---|---|")
        for e in events:
            lines.append(f"| {e.get('type','')} | {e.get('subject','')} | {e.get('detail','')} |")
    sent = rep.get("sentiment")
    if sent:
        lines.append(f"\n### 💭 情感倾向:**{sent}**")
        if rep.get("sentiment_reason"):
            lines.append(f"> {rep['sentiment_reason']}")
    if rep.get("summary"):
        lines.append("\n### 📝 摘要")
        lines.append(rep["summary"])
        kp = rep.get("key_points") or []
        if kp:
            lines.append("\n**要点**")
            lines += [f"- {p}" for p in kp]
    if rep.get("industry") or rep.get("topics") or rep.get("entities"):
        lines.append("\n### 🏷️ 主题分解")
        if rep.get("industry"):
            lines.append(f"- **行业**:{rep['industry']}")
        if rep.get("topics"):
            lines.append(f"- **主题**:{'、'.join(rep['topics'])}")
        if rep.get("entities"):
            lines.append(f"- **实体**:{'、'.join(rep['entities'])}")
    failed = rep.get("failed") or []
    if failed:
        lines.append(f"\n---\n⚠️ 以下 Agent 解析失败:{'、'.join(failed)}")
    return "\n".join(lines) if lines else "*(未抽取到结构化内容)*"


def analyze(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return "请输入研报/新闻/公告正文。"
    try:
        r = _post("/analyze", {"text": text})
    except Exception:
        return _backend_down()
    if r.get("intent") != "doc_analysis":   # 被路由成问答,如实展示
        return f"*(路由判定为问答)*\n\n{_answer_text(r.get('answer'))}"
    return _render_report(r.get("report", {}))


# ---------------- Tab2:金融问答 ----------------
def chat(message: str, history: list, session_id: str) -> tuple:
    message = (message or "").strip()
    if not message:
        return history, "", session_id
    if not session_id:                       # 每个会话一个 thread_id,多轮记忆的 key
        session_id = uuid.uuid4().hex
    history = history + [{"role": "user", "content": message}]
    try:
        r = _post("/chat", {"question": message, "session_id": session_id})
    except Exception:
        history.append({"role": "assistant", "content": _backend_down()})
        return history, "", session_id
    if r.get("intent") == "doc_analysis":   # 用户把文档发进了问答口
        reply = "*(检测为文档,已走分析流)*\n\n" + _render_report(r.get("report", {}))
    else:
        reply = _answer_text(r.get("answer"))
        sources = r.get("sources") or []
        if sources:
            src = "\n".join(
                f"- `{s.get('doc_id')}`(score {round(s.get('score', 0), 3)})" for s in sources
            )
            reply += f"\n\n**📚 参考来源（{len(sources)}）**\n\n{src}"
    history.append({"role": "assistant", "content": reply})
    return history, "", session_id


# ---------------- Tab3:知识库上传 ----------------
def upload(doc_id: str, text: str):
    doc_id, text = (doc_id or "").strip(), (text or "").strip()
    if not doc_id or not text:
        return "doc_id 和正文都要填。", gr.skip()
    try:
        r = _post("/upload", {"doc_id": doc_id, "text": text})
    except Exception:
        return _backend_down(), gr.skip()
    return (f"✅ 已入库 `{r['doc_id']}`:新增 {r['chunks_added']} 块,知识库共 {r['kb_total']} 块。",
            health_md())


def upload_pdf(path: str):
    if not path:
        return "请先选择 PDF 文件。", gr.skip()
    try:
        with open(path, "rb") as f:
            r = requests.post(f"{BASE_URL}/upload/pdf",
                              files={"file": (os.path.basename(path), f, "application/pdf")},
                              timeout=TIMEOUT)
        r.raise_for_status()
        d = r.json()
    except Exception:
        return _backend_down(), gr.skip()
    if d.get("error"):
        return f"⚠️ `{d['doc_id']}`:{d['error']}", gr.skip()
    return (f"✅ 已入库 `{d['doc_id']}`:新增 {d['chunks_added']} 块,知识库共 {d['kb_total']} 块。",
            health_md())


# ---------------- 组装界面 ----------------
def build():
    with gr.Blocks(title="FinSight · 金融研报多Agent分析") as demo:
        gr.Markdown("# 📈 FinSight — 金融研报多Agent分析系统")
        status = gr.Markdown(health_md())

        with gr.Tab("研报分析"):
            doc_in = gr.Textbox(lines=10, label="研报 / 新闻 / 公告正文",
                                value=DEMO_REPORT, placeholder="粘贴一段财经正文…")
            analyze_btn = gr.Button("分析", variant="primary")
            report_out = gr.Markdown(label="结构化报告")
            analyze_btn.click(analyze, inputs=doc_in, outputs=report_out)

        with gr.Tab("金融问答"):
            sess = gr.State(None)   # 本会话 thread_id;清空时重置 → 新会话、新记忆
            chatbot = gr.Chatbot(height=420, label="对话（多轮记忆 + RAG 自动检索）")
            q_in = gr.Textbox(label="问题", placeholder="如:市盈率和市净率的区别？")
            with gr.Row():
                send_btn = gr.Button("发送", variant="primary")
                clear_btn = gr.Button("清空")
            send_btn.click(chat, inputs=[q_in, chatbot, sess], outputs=[chatbot, q_in, sess])
            q_in.submit(chat, inputs=[q_in, chatbot, sess], outputs=[chatbot, q_in, sess])
            clear_btn.click(lambda: ([], "", None), outputs=[chatbot, q_in, sess])

        with gr.Tab("知识库上传"):
            up_out = gr.Markdown()
            with gr.Tab("PDF 研报"):
                up_file = gr.File(label="研报 / 财报 PDF", file_types=[".pdf"], type="filepath")
                pdf_btn = gr.Button("解析并入库", variant="primary")
                pdf_btn.click(upload_pdf, inputs=up_file, outputs=[up_out, status])
            with gr.Tab("文本"):
                up_id = gr.Textbox(label="doc_id", placeholder="如:research_001")
                up_text = gr.Textbox(lines=8, label="正文", placeholder="要入库的研报/资料文本…")
                up_btn = gr.Button("入库", variant="primary")
                up_btn.click(upload, inputs=[up_id, up_text], outputs=[up_out, status])

        demo.load(health_md, outputs=status)   # 打开页面刷新一次后端状态
    return demo


if __name__ == "__main__":
    build().launch(server_port=int(os.environ.get("FINSIGHT_UI_PORT", 7860)))
