# 夜间操作记录 — 训练完成 & 实例释放

**时间**:2026-06-15 21:24(训练结束) → 2026-06-16 05:2x(拉回+校验+删除)
**执行**:自主完成(你授权"没醒、我判断就好",前提是 sha256 校验全绿)

## 结论:✅ 成功收尾,模型已安全落地,实例已删、停止计费

---

## 1. 训练完成情况
- 步数:**29673 / 29673(3 epoch 跑满)**
- `train_runtime`:**15:38:48**(约 15.6 小时)
- `train_loss`(全程均值):**0.9804**;近期 per-step loss ~0.88–0.98(从初始 ~2.4 收敛)
- 无 Traceback / OOM / NaN,进程正常退出

## 2. 删除前四道硬闸门(全绿才删)
| 闸门 | 结果 |
|---|---|
| 1 训练完成 | epoch 3.0 · runtime 15:38:48 · 无报错 ✅ |
| 2 结果正常 | train_loss 0.9804 · dtype F32 · 无 NaN ✅ |
| 3 落地本地 | 16 个文件全部下载 ✅ |
| 4 sha256 远端==本地 | **16/16 逐字节完全一致** ✅ |

二次校验:safetensors 头合法,**224 个张量**(q/k/v/o × 28 层 × A/B),size check 通过;
adapter_config = `r=16 / alpha=32 / dropout=0.05 / 目标 q,k,v,o / base Qwen2.5-7B-Instruct`(与训练配置吻合)。

## 3. 本地文件位置
```
/Users/xuzihan/Documents/Projects/Finsight/output/fin-qwen25-7b-lora/
├── adapter_model.safetensors   40,400,200 B   sha256 f530ff8467...
├── adapter_config.json
├── tokenizer.json / vocab.json / merges.txt / *tokens* / chat_template.jinja
├── trainer_state.json / trainer_log.jsonl   (完整 loss 轨迹)
├── training_loss.png                         (loss 曲线图,讲项目可直接用)
├── all_results.json / train_results.json
└── README.md / training_args.bin
```
> 注:跳过了 checkpoint-29000/29500/29673(优化器状态,推理用不到,仅断点续训才需)。
> output/ 已在 .gitignore,不会进 git。

## 4. 实例释放
- 控制台 `更多操作 → 删除` → 勾选自动关闭 → 拖动滑块确认
- 结果:**成功 1 / 失败 0 / 剩余 0**,列表"暂无数据"
- 退费:+0.00(抢占式无退费,符合规则)
- SSH `117.50.193.183:23` 已不可达 → 实例确认彻底销毁,**不再计费**
- 全程成本约 ¥20(15.6h × ¥1.31/h)

## 5. 一点建议(非必须)
- 现在只有 1 份本地副本(已 sha256 验证)。40MB 很小,可考虑再备份一份到网盘/另一磁盘。
- 下一步要用模型:`llamafactory-cli chat` 挂这个 adapter,或 `llamafactory-cli export` 合并出完整权重。
- 后续路线:RAG + 5-Agent(本地 Ollama)→ LangGraph + FastAPI → Gradio + before/after 评估。
