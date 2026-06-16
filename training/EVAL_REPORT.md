# 微调 before/after 评估报告

> 2026-06-16 · base `qwen2.5:7b-instruct` vs 微调 `finsight-qwen`(LoRA 合并 + Q4_K_M)
> 脚本:`training/evaluate.py` · 原始数字:`training/eval_report.json`

---

## 1. 结论(TL;DR)

**微调在 4 个结构化任务上明显更好,但开放问答(qa)退化 → 按任务路由模型,不一刀切。**

- 上线策略:`event / sentiment / summary / topic` 用 **finsight-qwen**;`qa`(RAG 问答)保留 **base**。
- 落点:正好对应 `agents/llm.py` 的"每 agent 单点切换模型"设计。

---

## 2. 这个结论怎么来的(产物链路)

训练产物是一份 LoRA adapter(`output/fin-qwen25-7b-lora/`,40MB),它本身不能直接服务,要先变成可调用端点:

```
LoRA adapter (safetensors)
   │  peft merge_and_unload —— 把低秩增量焊进 base fp16 权重
   ▼
合并全量权重 (.models/finsight-qwen-merged, 15GB fp16)
   │  llama.cpp convert_hf_to_gguf.py —— 转 GGUF f16
   ▼
finsight-qwen-f16.gguf (15GB)
   │  ollama create --quantize q4_K_M —— 量化到与 base 同精度
   ▼
Ollama 模型 finsight-qwen (4.7GB, 可服务)
```

**踩坑记录**:最初用 `ollama create` 直接导入合并后的 safetensors 目录,推理时 metal 后端 segfault
(`llama runner terminated: exit status 2`)。原因是 Ollama 自带的 safetensors→GGUF 转换器对
transformers 5.x 新存储格式处理有瑕疵(合并目录只有 `tokenizer.json`、无 `vocab.json/merges.txt`)。
**换 llama.cpp 官方 `convert_hf_to_gguf.py` 转换后正常** —— vocab/merges/special tokens 都正确写入。

---

## 3. 怎么对比的(评估方法)

### 3.1 公平性三铁律(A/B 最容易翻车处)
1. **同一份测试集**:训练时就切好、去过跨集泄漏的 held-out `finsight_eval.jsonl`(16,419 条)。
2. **分层抽样**:每个 agent 各抽 120 条(固定 `seed=42`,可复现),共 600 条。
3. **唯一变量是模型**:两个模型用**完全相同**的 prompt 拼接(`instruction + "\n" + input`,对齐训练格式)、
   `temperature=0`、同 `seed`、同对话模板、同 Q4_K_M 精度。

### 3.2 按任务选指标(一个指标打不了天下)
| Agent | 指标 | 为什么这么选 |
|---|---|---|
| sentiment | 准确率 + macro-F1 | 纯 3 分类,客观、与措辞无关,最干净的硬指标 |
| topic(FINNL) | 类别准确率 | 15 类分类,可从输出抽标签 |
| summary / event / topic(FINRE) | ROUGE-L(字级) | 生成任务,看与标准答案 n-gram 重合 |
| qa | **LLM-as-judge 成对胜率** | 开放问答,ROUGE 不可靠,需语义评判 |

- **ROUGE-L**:字级 LCS F1(中文标准做法,去标点空白)。
- **macro-F1**:逐标签算 F1 再平均,抗类别不平衡。
- **LLM-judge**:裁判用 **qwen3:8b**(与被测不同源,避免自偏好),每条问答 **A/B 位置互换跑两轮**,
  消除"裁判偏好某个位置"的偏差,折算成微调视角的胜/负/平。

---

## 4. 结果

| Agent | 指标 | base | 微调 | Δ |
|---|---|---|---|---|
| sentiment | 准确率 | 0.275 | **0.742** | **+0.467** |
| sentiment | macro-F1 | 0.329 | **0.729** | **+0.400** |
| sentiment | 解析失败数 | **61/120** | **0/120** | — |
| topic | FINNL 类别准确率 | 0.704 | **0.864** | +0.159 |
| event | ROUGE-L | 0.082 | 0.796 | +0.714 |
| summary | ROUGE-L | 0.264 | 0.544 | +0.281 |
| topic | ROUGE-L | 0.111 | 0.543 | +0.432 |
| qa | ROUGE-L | 0.218 | 0.318 | +0.100 |
| **qa** | **LLM-judge 微调胜率** | — | **20.8%** | ❌ base 赢 188 / 微调赢 50 / 平 2(共 240 次) |

### 怎么解读
- **sentiment 是最硬的证据**:base 120 条里有 61 条答不出可解析标签(抽查可见它答"这句话看起来像网络用语…"
  就没了),微调 0 条失败、准确率翻近 3 倍 → "输出格式稳定性 + 判断敏锐度"被数据证实。
- **event ROUGE 0.08→0.80 含风格匹配成分**:base 爱写长段解释,gold 是短实体,ROUGE 天然偏向学了
  数据集话术的微调。说明"学会了任务格式",但别当成纯正确率。
- **qa 退化是关键发现**:ROUGE 微涨但 LLM-judge 大跌。微调被结构化数据压得回答更短更白、丢了 base 的
  分点详述,裁判更偏好 base;还偶发 `答案：<` 模板残留。**这正是为什么不能只看 ROUGE** —— ROUGE 与
  人类偏好背离,开放生成必须上 judge/人工。

---

## 5. 复现方式

```bash
# 服务化(一次性)
.venv-merge/bin/python training/merge_adapter.py
.venv-merge/bin/python .models/llama.cpp/convert_hf_to_gguf.py \
    .models/finsight-qwen-merged --outfile .models/finsight-qwen-f16.gguf --outtype f16
cd .models && ollama create finsight-qwen -f finsight2.Modelfile --quantize q4_K_M

# 评估
.venv/bin/python training/evaluate.py --n 120 \
    --base qwen2.5:7b-instruct --ft finsight-qwen --judge qwen3:8b
```

可作为**回归基线**:每次模型/提示词变更后重跑,确保任何 agent 不出现退化。
