---
title: FinSight
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

<!-- 上面的 YAML 供 Hugging Face Spaces 读取(Docker SDK,必须在文件最顶部);GitHub 会渲染成表格,可忽略。 -->

# FinSight · 金融研报多Agent分析系统

> 上传研报/财报正文或输入财经问题 → 多 Agent 并行分析 / RAG 问答 → 输出结构化报告。
> 一个覆盖 **LLM 微调 · RAG · LangGraph 多Agent · FastAPI · Gradio** 全链路的端到端 Demo。

```
Gradio 前端  →  FastAPI 接口层  →  LangGraph 状态机  →  Qwen2.5-7B(Ollama) + 混合检索 RAG
```

## 亮点

- **LoRA 微调**:Qwen2.5-7B 在 FinCUGE + BAAI 约 16 万条金融指令上微调(LoRA r=16/α=32)。
- **分任务路由模型**:before/after 验收发现微调赢结构化任务、退化开放问答 → 4 个分析 Agent 用微调模型,QA 保留 base(见 [评估结论](#模型与评估))。
- **LangGraph 编排**:router 条件路由 → 4 Agent 并行扇出 → synthesis 汇总;QA 走 RAG 问答流。
- **混合检索 RAG**:BM25(jieba 分词)+ 语义向量(bge-m3)经 **RRF 融合**,答案带来源引用,上传即可检索。
- **FastAPI 接口层**:5 个接口含流式输出;前后端分离,前端为纯 HTTP 客户端。

## 架构

```
用户输入(研报正文 / 财经问题)
        ↓
   Gradio 前端(frontend/app.py)
        ↓  HTTP
   FastAPI 接口层(api/main.py)
        ↓
   Router Agent(意图分类)
    ↙                    ↘
文档分析流                  问答流
    ↓                       ↓
4 个 Agent 并行扇出        RAG 混合检索(BM25 + bge-m3 / RRF)
 ├─ 事件检测                  ↓
 ├─ 情感分析              QA Agent(base,注入检索上下文)
 ├─ 摘要生成                  ↓
 └─ 主题分解              答案 + 来源引用
    ↓
Synthesis(确定性汇总)
    ↓
结构化报告
```

## 技术栈

| 模块 | 选型 |
|------|------|
| 基座模型 | Qwen2.5-7B-Instruct |
| 微调 | LoRA(r=16, α=32),LLaMA-Factory v0.9.3,RTX4090 24G |
| 推理服务 | Ollama(本机) |
| Agent 编排 | LangGraph |
| 向量库 | ChromaDB(cosine,自算向量写入) |
| Embedding | bge-m3(1024 维,中文) |
| 检索 | BM25(rank-bm25 + jieba)+ 语义 / RRF 融合 |
| 后端 | FastAPI + uvicorn |
| 前端 | Gradio |

## 快速开始

### 1. 前置:Ollama 与模型

安装 [Ollama](https://ollama.com),拉取基座与向量模型:

```bash
ollama pull qwen2.5:7b-instruct   # QA / router(base)
ollama pull bge-m3                # 中文向量(1024 维)
```

> 微调模型 `finsight-qwen` 需由 LoRA adapter 本地合并导入(peft merge → llama.cpp 转 GGUF → `ollama create --quantize q4_K_M`),
> 详见 [`training/EVAL_REPORT.md`](training/EVAL_REPORT.md)。**没有它也能跑**:把 `agents/analysts.py` 里的 `FT = "finsight-qwen"`
> 改成 `FT = "qwen2.5:7b-instruct"`,4 个分析 Agent 会退回 base 模型。

### 2. Python 环境与依赖

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. 启动(两条命令)

```bash
# 终端 1 — 后端
.venv/bin/uvicorn api.main:app --port 8000

# 终端 2 — 前端
.venv/bin/python frontend/app.py     # 打开 http://localhost:7860
```

前端地址可用环境变量覆盖:`FINSIGHT_API`(后端地址,默认 `http://localhost:8000`)、`FINSIGHT_UI_PORT`(前端端口,默认 7860)。

### 4. 冒烟测试(可选)

```bash
.venv/bin/python -m agents.demo     # 路由 + 5 Agent
.venv/bin/python -m rag.demo        # 端到端混合检索
.venv/bin/python -m graph.demo      # LangGraph 编排
```

## 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET  | `/health` | 健康检查 + 知识库块数 + 模型路由 |
| POST | `/analyze` | 文档分析(router → 4 Agent 并行 → synthesis) |
| POST | `/chat` | RAG 问答(自动检索,返回答案 + 来源) |
| POST | `/chat/stream` | 问答流式输出(text/plain 逐块) |
| POST | `/upload` | 文本入库,即时刷新检索器 |

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question":"市盈率和市净率有什么区别？"}'
```

## 项目结构

```
finsight/
├── data/        # 数据下载 + 预处理(FinCUGE + BAAI → Alpaca)
├── training/    # LLaMA-Factory 配置 + LoRA 合并 + before/after 评估
├── rag/         # 分块 + bge-m3 向量化 + ChromaDB + BM25/RRF 混合检索
├── agents/      # 5 Agent 声明 + 意图路由 + 统一 LLM 客户端
├── graph/       # LangGraph 状态机编排(并行扇出 + reducer 汇总)
├── api/         # FastAPI 接口层
└── frontend/    # Gradio 前端(纯 HTTP 客户端)
```

## 模型与评估

held-out 分层抽样、每 Agent 120 条、同 prompt/解码,按任务选指标。完整报告见 [`training/EVAL_REPORT.md`](training/EVAL_REPORT.md)。

| 任务 | 指标 | base | 微调 | 决策 |
|------|------|------|------|------|
| sentiment | 准确率 | 0.275 | **0.742** | 用微调 |
| event | ROUGE-L | 0.082 | **0.796** | 用微调 |
| summary | ROUGE-L | 0.264 | **0.544** | 用微调 |
| topic | 准确率 | 0.704 | **0.864** | 用微调 |
| qa | LLM-judge 胜率 | **base 胜** | 20.8% | **保留 base** |

**关键教训**:qa 的 ROUGE 微涨但 LLM-judge 下跌 —— 开放生成不能只看 ROUGE。结论落到"分任务路由模型",
正好对应 `agents/llm.py` 的每-Agent 单点切换设计。

## 数据

| 数据集 | 规模 | 对应 Agent |
|--------|------|-----------|
| FinCUGE(事件/情感/摘要/分类关系) | ~12 万 | event / sentiment / summary / topic |
| BAAI 金融中文(deita 质量分筛选) | ~4 万 | qa |
| **合计** | **~16 万** 训练 + 1.6 万评估 | 5 Agent 全覆盖 |

预处理(`data/preprocess.py`):券商广告清除、情感标签归一为三分类、跨集泄漏剔除。详见 [`FinSight-PLAN.md`](FinSight-PLAN.md) 数据策略。

## 路线图

- [x] **Week 1** 数据处理 + LoRA 训练(RTX4090,15h38m,3 epoch,loss 0.98)
- [x] **Week 2** RAG 模块 + 5 Agent
- [x] **Week 3** LangGraph 编排 + FastAPI 接口层
- [x] **Week 4.1** Gradio 前端
- [ ] **Week 4** README 截图 · HF Spaces 部署 · 真实研报 PDF 入库 · RAG Ragas 评估

详细进度见 [`FinSight-PLAN.md`](FinSight-PLAN.md)。
