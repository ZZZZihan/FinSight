"""合并 LoRA adapter 到 base 权重,产出可服务的全量 safetensors。

用法(在 .venv-merge 下跑):
    .venv-merge/bin/python training/merge_adapter.py

产物:.models/finsight-qwen-merged/  (fp16 全量权重 + tokenizer)
之后用 `ollama create` 导入并量化为 Q4_K_M(与 base 同精度,保证对比公平)。
"""
import pathlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = ROOT / ".models" / "Qwen2.5-7B-Instruct"
ADAPTER = ROOT / "output" / "fin-qwen25-7b-lora"
OUT = ROOT / ".models" / "finsight-qwen-merged"

print(f"[1/4] 加载 base: {BASE}")
base = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float16, device_map="cpu"
)

print(f"[2/4] 挂 adapter: {ADAPTER}")
model = PeftModel.from_pretrained(base, ADAPTER)

print("[3/4] merge_and_unload(把 LoRA 增量焊进权重)")
model = model.merge_and_unload()

print(f"[4/4] 保存合并权重 → {OUT}")
OUT.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained(OUT)
print("✓ 合并完成")
