#!/usr/bin/env bash
# FinSight 一键训练 (AutoDL A100 40GB)
# 前置: 已 clone 本仓库、装好 LLaMA-Factory
set -e

# 国内机器走镜像加速模型下载
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

# 路径用相对 REPO_DIR,确保 dataset_info.json 的 ../data 解析正确
llamafactory-cli train training/train_config.yaml

echo "训练完成。LoRA 适配器在 ./output/fin-qwen25-7b-lora"
echo "合并权重: llamafactory-cli export training/merge_config.yaml  (需另写 merge_config)"
