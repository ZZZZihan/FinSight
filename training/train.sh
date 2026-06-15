#!/usr/bin/env bash
# FinSight 一键训练 (compshare RTX4090 24G,抢占式)
# 前置: 已 clone 本仓库、装好 LLaMA-Factory
# 抢占被回收后,重启实例再跑本脚本即可——会自动从最新 checkpoint 续跑
set -e

# 国内机器走镜像加速模型下载
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

OUT="./output/fin-qwen25-7b-lora"
# 找最新 checkpoint(按 checkpoint-<step> 的 step 数排序)
LATEST="$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)"

# 路径用相对 REPO_DIR,确保 dataset_info.json 的 ../data 解析正确
if [ -n "$LATEST" ]; then
    echo ">>> 发现断点 $LATEST,从此处续跑"
    llamafactory-cli train training/train_config.yaml resume_from_checkpoint="$LATEST"
else
    echo ">>> 全新训练"
    llamafactory-cli train training/train_config.yaml
fi

echo "训练完成。LoRA 适配器在 $OUT"
echo "⚠ 抢占式不支持关机不收费——下载完适配器后请直接释放实例"
echo "合并权重: llamafactory-cli export training/merge_config.yaml  (需另写 merge_config)"
