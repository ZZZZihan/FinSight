# FinSight — 金融研报多Agent分析系统

> 面向AI应用开发实习岗位的完整Demo项目
> 覆盖：LLM微调 · RAG · LangGraph多Agent · FastAPI · Gradio

---

## 项目概述

**定位**：上传研报/财报PDF或输入财经问题 → 多Agent并行分析 → 输出结构化报告

**技术亮点**：
- Qwen2.5-7B + LoRA 微调（FinCUGE+BAAI 约16万条金融指令数据）
- LangGraph 5Agent状态机编排
- 混合检索RAG（BM25 + 语义向量）
- FastAPI 异步接口 + Gradio 前端

---

## 技术选型

| 模块 | 技术 |
|------|------|
| 基座模型 | Qwen2.5-7B |
| 微调方法 | LoRA (r=16, alpha=32) |
| 微调框架 | LLaMA-Factory |
| 训练数据 | FinCUGE 13.8万 + BAAI金融 4万（AutoDL A100） |
| Agent框架 | LangGraph |
| 向量库 | ChromaDB |
| Embedding | BGE-base-zh |
| 后端 | FastAPI |
| 前端 | Gradio |

---

## 整体架构

```
用户输入（PDF 或 文本问题）
         ↓
    FastAPI 接口层
         ↓
   Router Agent（意图分类）
    ↙              ↘
文档分析流              问答流
    ↓                   ↓
4个并行Agent         RAG检索（ChromaDB）
  ├─ 事件检测Agent         ↓
  ├─ 情感分析Agent     Answer Agent
  ├─ 摘要生成Agent
  └─ 主题分解Agent
         ↓
   Synthesis Agent（汇总）
         ↓
    Gradio 前端展示
```

---

## 代码结构

```
finsight/
├── data/
│   ├── download_cfgpt.py       # 下载CFGPT数据
│   ├── preprocess.py           # 统一转为Alpaca格式
│   └── sample_540k.py          # 按比例采样54万
├── training/
│   ├── train_config.yaml       # LLaMA-Factory配置
│   ├── train.sh                # 一键启动训练
│   └── evaluate.py             # ROUGE + 人工评估
├── rag/
│   ├── indexer.py              # PDF解析+向量化
│   ├── retriever.py            # BM25+语义混合检索
│   └── knowledge_base/         # 存放研报PDF
├── agents/
│   ├── router.py               # 意图路由
│   ├── event_agent.py          # 事件检测
│   ├── sentiment_agent.py      # 情感分析
│   ├── summary_agent.py        # 摘要生成
│   ├── topic_agent.py          # 主题分解
│   └── qa_agent.py             # RAG问答
├── graph/
│   └── workflow.py             # LangGraph状态机编排
├── api/
│   └── main.py                 # FastAPI接口
├── frontend/
│   └── app.py                  # Gradio界面
└── notebooks/
    ├── 01_data_exploration.ipynb
    ├── 02_colab_training.ipynb
    └── 03_evaluation.ipynb
```

---

## 开发计划

### Week 1 — 数据处理 + 训练启动
> 目标：把训练任务挂上AutoDL，边跑边开发其他模块

- [x] **1.1** 租GPU实例（改用compshare RTX4090 24G 抢占式，非AutoDL A100，省成本）
- [x] **1.2** 下载数据集（FinCUGE 13.8万 + BAAI金融 12.2万 + DISC-FIN样例）
- [x] **1.3** 数据探索：查看各任务类型样本格式和分布
- [x] **1.4** 编写预处理脚本：清洗（字段错位/乱码）+ 统一Alpaca格式
- [x] **1.5** 构建训练集（15.97万条训练 + 1.51万条评估）
- [x] **1.6** 安装LLaMA-Factory（v0.9.3，py3.10兼容），配置train_config.yaml
- [x] **1.7** 启动并完成训练（RTX4090，15h38m，3 epoch，train_loss 0.98）
- [x] **1.8** 提交data/目录代码到GitHub

### Week 2 — RAG模块 + 单Agent实现
> 目标：RAG链路跑通，各Agent可独立测试

- [x] **2.1** 实现 `rag/indexer.py`：分块 → bge-m3向量化 → ChromaDB存储（PDF解析待2.3补）
- [x] **2.2** 实现 `rag/retriever.py`：BM25(jieba) + 语义 RRF混合检索
- [x] **2.3** 知识库:`rag/indexer.py:read_pdf`(pypdf 解析,支持路径/上传流)入库三条路径——CLI 批量(`python -m rag.ingest`,默认入 `rag/knowledge_base/`)、API `POST /upload/pdf`、前端「知识库上传」Tab 直传 PDF;seed 仍作回退,扫描件(无文本层)跳过
- [x] **2.4** 实现 `agents/router.py`：意图分类（文档分析 vs 问答）
- [x] **2.5** 事件检测Agent（`analysts.py:EVENT`，并入声明式 Agent 基类）
- [x] **2.6** 情感分析Agent（`analysts.py:SENTIMENT`，纯3分类）
- [x] **2.7** 摘要生成Agent（`analysts.py:SUMMARY`）
- [x] **2.8** 主题分解Agent（`analysts.py:TOPIC`）
- [x] **2.9** 问答Agent（`analysts.py:QA`，已接 RAG：`HybridRetriever.context()` → `QA.run(q, context=...)`，见 rag/demo.py）
- [x] **2.10** Agent冒烟测试（`agents/demo.py`，路由+5Agent全通过）

### Week 3 — LangGraph编排 + FastAPI接口
> 目标：完整流程端到端跑通

- [x] **3.1** 设计LangGraph State结构（`graph/workflow.py:FinState`，含 analyses reducer 累加并行结果）
- [x] **3.2** 实现 `graph/workflow.py`：router 条件路由 → 4Agent并行扇出 → synthesis 汇总；qa 走问答流
- [x] **3.3** 集成微调权重：先做 before/after 验收(`training/EVAL_REPORT.md`)，按结论**分任务路由**——
  event/sentiment/summary/topic 绑 `finsight-qwen`，qa 退化故保留 base（`agents/analysts.py:FT`）
- [x] **RAG 接进图的 qa 节点**：qa 流未显式给 context 时自动走 `HybridRetriever` 混合检索注入,返回答案 + 来源
- [x] **3.4** 实现 `api/main.py`：`/health` + `POST /analyze`(文档分析) + `POST /chat`(RAG问答,带来源) + `POST /upload`(入库,刷新检索器)
- [x] **3.5** 接口异步处理(同步图调用经 FastAPI 线程池并发) + 流式输出(`POST /chat/stream`,`chat_stream` 逐块)
- [x] **3.6** 端到端集成测试:5 接口实测通过(含上传后即时可检索、流式逐块到达)

### Week 4 — 前端 + 评估 + 收尾
> 目标：可展示的完整Demo，GitHub可直接运行

- [x] **4.1** 实现 `frontend/app.py`（Gradio界面，纯 HTTP 客户端接 FastAPI，三 Tab）
- [x] **4.2** 实现 `training/evaluate.py`：ROUGE评估 + 对比基座模型（见 EVAL_REPORT.md）
- [ ] **4.3** 整理 `notebooks/03_evaluation.ipynb`：可视化评估结果
- [x] **4.4** 编写 GitHub README（含架构图、快速启动、接口、评估结论）
- [~] **4.5** HF Spaces:Space 已建 + 代码已推送(`Maggei/finsight`,Docker SDK,正在构建);部署件 `Dockerfile`+`app.py` 单进程 + README front-matter,推理走可配置 OpenAI 兼容端点。**仅差最后一步:设 secrets(OPENAI_BASE_URL/API_KEY/MODEL_BASE/MODEL_FT)接托管 Qwen 端点 —— 暂跳过,待用户备好端点**
- [ ] **4.6** 整理简历项目描述（突出LangGraph/RAG/微调关键词）

---

## 训练配置参考

```yaml
# train_config.yaml
model_name_or_path: Qwen/Qwen2.5-7B-Instruct
method: lora
lora_rank: 16
lora_alpha: 32
lora_target: q_proj,v_proj,k_proj,o_proj
dataset: cfgpt_540k
num_train_epochs: 3
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 5e-5
output_dir: ./output/fin-qwen25-7b-lora
```

---

## 数据策略

> ⚠️ 2026-06-10 变更：CFGPT论文宣称的160万指令数据实际未开源（仓库只有几十条样例）。
> 改用以下验证过可下载的开源数据集，总量约16万条。

| 数据集 | 规模 | 对应Agent | 任务标签 |
|--------|------|----------|---------|
| FinCUGE 事件类 | 53.6k | 事件检测Agent | FINQA事件抽取19.9k + FINCQA因果事件22k + FINESE事件主体11.8k |
| FinCUGE 情感类 | 20.2k | 情感分析Agent | FINFE论坛情绪16.2k + FINNSP负面识别4k |
| FinCUGE 摘要 | 28.8k | 摘要生成Agent | FINNA新闻摘要 |
| FinCUGE 分类/关系 | 20.6k | 主题分解Agent | FINNL新闻分类7.1k + FINRE关系抽取13.5k |
| BAAI金融中文 | 40.1k | 问答Agent | 对话式金融问答（带deita质量分可筛选） |
| **合计** | **~163k** | — | 另有FinCUGE eval集15.2k做评估 |

**相比CFGPT方案的优势**：FinCUGE任务标签与4个Agent一一对应，可按Agent分别评估微调效果；
自带15k评估集；训练时间从36-48h降至12-20h。
**已知数据噪声**（预处理需处理）：部分FINQA/FINCQA样本正文误入instruction字段、网页乱码字符（如`????`）、
FINFE输出表述不统一（"中性。"/"所属情感是中性。"）。

---

## 面试考点对照

| JD考点 | 项目体现 | 能讲的技术细节 |
|--------|---------|--------------|
| LangGraph多Agent | 5Agent + 状态机编排 | State设计、并行节点、条件路由 |
| RAG全链路 | 混合检索 | BM25+语义融合、分块策略、召回优化 |
| LLM微调 | LoRA + 54万金融数据 | 参数选择、训练曲线、ROUGE评估 |
| FastAPI | 3个异步接口 | 流式输出、异步处理 |
| Memory | LangGraph State持久化 | 多轮对话历史管理 |
| LangChain Chain | Agent内部Chain编排 | 工具调用、提示词模板 |

---

## 进度日志

### 2026-06-10
- [x] 完成需求调研（医疗/法律/金融方向对比）
- [x] 确定技术选型（Qwen2.5-7B + CFGPT + LangGraph）
- [x] 完成项目架构设计
- [x] 创建GitHub仓库并推送：https://github.com/ZZZZihan/FinSight
- [x] LangGraph State/checkpoint机制验证（模拟脚本：并行扇出、reducer合并、SQLite持久化均跑通）
- [x] 本机部署 qwen2.5:7b-instruct（Ollama，M2 Ultra 64GB）
- [x] 基座模型金融能力基线测试：4个Agent prompt全部跑通
  - 事件检测：5类事件全部正确提取
  - 情感分析：判断"中性"，依据合理但偏保守
  - 摘要/主题分解：可用，深度一般
  - 推理速度：首次22.6s（含模型加载），后续0.4-0.8s/次
  - 结论：基线可用；微调价值点 = 输出格式稳定性 + 金融术语专业度 + 情感判断敏锐度
- [x] **数据源重大变更**：核实CFGPT全量数据未开源（仓库仅样例），改用FinCUGE(13.8万)+BAAI金融(12.2万)
- [x] 完成数据下载：data/raw/ 共26万条原始数据，中文可用约16.3万条
- [x] 数据探索：8类任务样本质量确认，记录3类噪声待清洗

### 2026-06-12
- [x] 完成预处理脚本 data/preprocess.py：
  - 券商广告整句清除（关键词匹配整句删除，枚举文案不可靠——变体太多）
  - FINFE情感标签归一（统一为"积极/消极/中性"，多标签/无标签样本剔除）
  - BAAI筛选：中文 + deita质量分>=7 + 首轮对话转Alpaca
  - 去重1,085条、超长15条、空字段4条；复检广告/乱码残留0条
- [x] 产出：finsight_train.jsonl 159,727条 / finsight_eval.jsonl 15,125条
  - agent分布: event 53.3k / qa 37.6k / summary 28.8k / topic 20.3k / sentiment 19.6k
- [ ] 下一步：LLaMA-Factory训练配置 + AutoDL租卡启动训练

### 2026-06-15
- [x] 方案审计（多维评审）+ 数据修复，开训前的3个拦路问题已解决：
  - **B1 QA零评估**：BAAI按key确定性切出1,475条做qa held-out进eval（此前eval无qa，最值钱的RAG/长文本能力无法度量before/after）
  - **B2 sentiment混格式**：FINNSP（负面主体识别，本质NER抽取）从sentiment改归event；sentiment现为纯3分类（积极/消极/中性），修复"输出格式稳定性"卖点
  - **I3 跨集泄漏**：存eval前减去train的(instruction+input)，剔除181条train/eval重合（其中105条输出全同，集中在sentiment）
  - **清理**：删除DISC-FIN死代码（仅100行样例×4、从未被预处理引用、含乱码）及raw样例文件
- [x] 重跑产出：finsight_train.jsonl **158,252条** / finsight_eval.jsonl **16,419条**
  - train agent分布: event 57.3k / qa 36.2k / summary 28.8k / topic 20.3k / sentiment 15.6k
  - eval agent分布: event 7.1k / summary 3.6k / topic 2.3k / sentiment 1.9k / qa 1.5k（5个agent全覆盖）
  - 复检：sentiment纯3分类✓、train/eval重合0✓
- [x] 写真实训练配置 training/：dataset_info.json（注册两个jsonl）+ train_config.yaml（指向finsight_train、train_on_prompt:false、接eval_dataset、qwen模板）+ train.sh一键启动
- [x] 改用 **compshare RTX4090 24G 抢占式**（非AutoDL A100，省成本）：conda py310、LLaMA-Factory v0.9.3（py3.10兼容）、tar-over-ssh传仓库+数据、断点续跑应对回收

### 2026-06-16
- [x] **LoRA训练完成**（compshare RTX4090 24G 抢占式，全程~¥20）
  - 29673/29673步（3 epoch跑满）、train_runtime **15:38:48**、train_loss **0.9804**（近期per-step ~0.88-0.98，从初始~2.4收敛）
  - 关键调参：bs=2 × grad_accum=8（有效16）+ gradient_checkpointing，24G显存稳定占~22.6G；训练期关周期eval（1.6万评估集每500步全量会让时长翻倍，改训练后独立脚本）
- [x] **adapter安全拉回本地并校验**：output/fin-qwen25-7b-lora/，16文件逐一 **sha256 远端==本地**；safetensors头校验224张量（q/k/v/o×28层×A/B）、r=16/alpha=32、base Qwen2.5-7B吻合
- [x] **释放抢占实例停止计费**（spot不支持关机不收费，唯有删除）；详见 TEARDOWN_RECORD.md
- [x] **Week2 Agent层落地**（本机 Ollama / qwen2.5:7b-instruct 调试，无新增依赖，纯 requests 调 REST + format:json 强制结构化）：
  - `agents/llm.py` 统一 LLM 客户端（换微调模型只改此处）、`base.py` Agent基类（调用+JSON解析+兜底）
  - `analysts.py` 5个Agent声明（提示词对齐微调任务）、`router.py` 意图路由（doc_analysis/qa）、`__init__.py:analyze()` 串行编排
  - `demo.py` 冒烟测试通过：路由分类正确；事件/情感/摘要/主题/QA 全部 ok=true、JSON稳定
- [x] **Week2 RAG链路落地**（rag/ 模块，本机 Ollama 向量化,零 torch 依赖）：
  - `embed.py` 向量化(可配置模型)、`indexer.py` 分块+ChromaDB持久化(自算向量,不走Chroma默认embedder)、`retriever.py` BM25(jieba)+语义 **RRF融合**、`seed_corpus.py` 种子金融知识、`demo.py` 端到端测试
  - **检索质量踩坑→修复**:初用 nomic-embed-text 中文检索差(把正确的PB排到最后),换 **bge-m3**(中文SOTA,1024维,对齐PLAN的BGE选型)后 Top-3 = PE→PB→现金流 正确;QA答案被检索内容grounding✓
  - 依赖:chromadb 1.5.9 + rank-bm25 + jieba(均有 py3.14 wheel,无需 torch)
- [x] **微调模型验收闸门**（本机服务化 + before/after 评估）：
  - 服务化：peft 合并 LoRA→全量权重 → llama.cpp `convert_hf_to_gguf.py` 转 GGUF → `ollama create --quantize q4_K_M` → `finsight-qwen`（踩坑：Ollama 自带 safetensors 转换器对 transformers 5.x 有 bug 会 segfault，改用 llama.cpp 官方脚本解决）
  - 评估 `training/evaluate.py`：held-out 分层抽样每 agent 120 条，同 prompt/解码/精度，按任务选指标
  - **结论（`training/EVAL_REPORT.md`）**：微调赢结构化任务（sentiment 准确率 0.275→0.742、解析失败 61→0；topic/event/summary ROUGE 大涨），但 **qa LLM-judge 仅 20.8% 胜率（退化）** → **按任务路由模型**
  - 教训：ROUGE 与 LLM-judge 背离（qa ROUGE 微涨但 judge 跌），开放生成必须看 judge
- [x] **Week3 LangGraph 编排落地**（`graph/workflow.py`）：router 条件路由 + 4Agent 并行扇出 + synthesis 汇总；实测微调在 agent JSON prompt 上合法率 12/12（无"对齐税"），按验收结论绑定模型；`graph/demo.py` 冒烟通过（文档流并行 4.5s、问答流走 base）
- [x] **Week3 FastAPI 接口层落地**（`api/main.py`）：RAG 接进图的 qa 节点(自动检索+返回来源)；
  `/health` `/analyze` `/chat` `/chat/stream`(流式) `/upload`(入库即刷新检索器) 五接口端到端实测通过;
  全请求统一经 LangGraph 执行,同步图调用走 FastAPI 线程池并发;新增依赖 fastapi+uvicorn
- [ ] 下一步：Week4 Gradio 前端 + README + 部署；Week2 2.3 真实研报PDF入库；给 RAG 补 Ragas 评估

### 2026-06-17
- [x] **Week4.1 Gradio 前端落地**（`frontend/app.py`，~130 行，纯 HTTP 客户端经 `requests` 调 FastAPI，
  不 import graph/agents/rag，保持前后端分离便于 HF Spaces 部署；`gradio>=5`，实测装到 gradio 6.18/py3.14）：
  - 三 Tab + 顶栏健康检查：**研报分析**（`/analyze`→结构化报告：事件表/情感+依据/摘要+要点/行业主题实体）、
    **金融问答**（`/chat`→答案 + 参考来源 doc_id/score，取非流式以展示 RAG 来源引用）、**知识库上传**（`/upload`→回显块数并刷新顶栏）
  - 端到端实测通过：analyze 渲染贵州茅台业绩报告无 failed；chat 问 PE/PB 答案合理且来源命中 PE→PB→ROE→现金流；
    上传新文档库 5→6 块、顶栏刷新、随即问答命中新 doc（验证 `refresh_retriever`）；后端不可达时 UI 友好降级不崩
  - 踩坑：gradio 6 移除 `Chatbot(type=...)` 且默认 sanitize HTML（`<details>` 被剥）→去掉 type、来源改纯 markdown；
    `/chat` 的 `answer` 是 `{"answer": "..."}` 嵌套 dict 不是裸字符串→加 `_answer_text()` 安全取值

### 2026-06-21
- [x] **Week2.3 真实研报 PDF 入库**：`rag/indexer.py:read_pdf`（pypdf,支持路径/上传流,扫描件无文本层跳过）+ 三条入库路径——
  CLI 批量 `rag/ingest.py`（默认入 `rag/knowledge_base/`,`--reset` 可清空)、API `POST /upload/pdf`、前端「知识库上传」Tab 直传;
  实测样例 PDF→24 块、检索命中、计数刷新;`*.pdf` gitignore,seed 仍作回退
- [x] **Week4.5 可配置推理后端 + HF Spaces 部署件**：
  - `agents/llm.py`/`rag/embed.py` 加 env 驱动 OpenAI 兼容后端(`LLM_BACKEND`/`EMBED_BACKEND=openai`,纯 requests 无新依赖),
    模型名 env 化(`MODEL_BASE`/`MODEL_FT`);默认仍 Ollama,零回归
  - **验证手法**:Ollama 自带 `/v1`,把 openai 模式指回本机 `/v1` → chat(JSON)/流式/1024维 embeddings 全通;
    再以完整部署配置起 `app.py` 跑 `/chat`,答案+RAG 来源正确
  - `app.py`(单进程:线程起 FastAPI + 前台 Gradio,空库自动 seed)+ `Dockerfile`(Docker SDK,7860)+ `.dockerignore` + README front-matter
  - **已建 Space 并推送**:`Maggei/finsight`(公开,Docker SDK,构建中);推送前剔除 `notes/`(个人面试笔记)走临时 space-deploy 分支
  - 踩坑:HF 要求 YAML front-matter 在 README 最顶部,注释置前会"missing yaml metadata"→挪到第一行
  - **仅差 secrets**(接托管 Qwen 端点)→ 本次暂跳过,待用户备好端点;微调 `finsight-qwen` 仅本地 GGUF,上 Space 需自托管否则 `MODEL_FT` 退 base
- [x] **多轮对话 Memory**(JD 考点:LangGraph State 持久化 + 多轮历史):
  - `graph/workflow.py` 加 `MemorySaver` checkpointer + `history`(operator.add reducer);`analyze(session_id=...)` 按 thread_id 持久化,
    不给 session 则用一次性 thread(文档分析/无会话问答互不串)
  - `qa_node` 读累计 history 注入 LLM、回答后只追加本轮 user+assistant;`llm.chat`/`Agent.run` 加 `history` 透传(system 与 user 之间)
  - API `/chat` 加 `session_id`;前端 `gr.State` 持会话 id,清空即重置→新记忆
  - **验证**:同 session "我偏好低风险/股息"→下轮"我的偏好是?"准确召回;新 session 同问答"未说明"(对照成立);指代消解("它和市净率区别"→它=市盈率);doc 流无回归(4Agent 并行 4.1s)
- [x] **RAG 评估**(`rag/evaluate.py`,复刻 Ragas 四指标,纯 requests + LLM-judge):
  - 不用 ragas 库:0.4.3 硬 import langchain 旧版 `ChatVertexAI`,与运行时 langgraph 1.2(langchain 1.3)冲突,降级会动核心依赖 → 按指标定义自实现,口径对齐
  - 指标:context_recall / context_precision(MRR)/ faithfulness(LLM-judge 防编造)/ answer_relevancy;种子语料 8 题 + **域外3题 + 编造探针**做区分性对照
  - 结果:域内 recall/MRR/relev=1.0、faithfulness 0.875(1 条 judge 误判);**域外 faithfulness=0、探针=0** → 证明指标能区分、judge 非橡皮图章(印证 LLM-judge 噪声)
- [ ] 下一步：HF secrets 待补(接托管端点后跑通 Space);可选 评估可视化 notebook / 简历描述

---

## 参考资源

- CFGPT数据集：https://github.com/TongjiFinLab/CFGPT
- LLaMA-Factory：https://github.com/hiyouga/LLaMA-Factory
- Qwen2.5：https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
- BGE Embedding：https://huggingface.co/BAAI/bge-base-zh-v1.5
- LangGraph文档：https://langchain-ai.github.io/langgraph/
