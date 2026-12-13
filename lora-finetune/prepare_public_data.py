#!/usr/bin/env python3
"""
下载并准备 Alpaca-GPT4-zh 公开数据集
使用 datasets 库从 hf-mirror 加载
"""
import os
import json
import re
import random
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import datasets

OUTPUT_PATH = "data/public_chat.jsonl"
MAX_SAMPLES = 500
SEED = 42
SYSTEM_PROMPT = "你是一个乐于助人的中文 AI 助手，回答要简洁准确。"

def is_chinese(text):
    return bool(re.search(r'[\u4e00-\u9fff]', text))

def main():
    os.makedirs("data", exist_ok=True)

    print("[加载] shibing624/alpaca-zh ...")
    ds = datasets.load_dataset("shibing624/alpaca-zh", split="train")
    print(f"  原始: {len(ds)} 条, 列: {ds.column_names}")

    cleaned = []
    seen = set()
    skipped = 0

    for r in ds:
        instruction = (r.get("instruction") or "").strip()
        input_field = (r.get("input") or "").strip()
        output = (r.get("output") or "").strip()

        if not instruction or not output:
            skipped += 1; continue
        if not is_chinese(instruction) and not is_chinese(output):
            skipped += 1; continue
        if len(instruction) + len(output) + len(input_field) > 800:
            skipped += 1; continue
        if instruction in seen:
            skipped += 1; continue

        seen.add(instruction)
        user_content = instruction
        if input_field:
            user_content += "\n\n背景信息: " + input_field

        cleaned.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": output},
            ]
        })

    print(f"[清洗] {len(cleaned)} 条有效（剔除 {skipped} 条）")

    random.seed(SEED)
    sampled = random.sample(cleaned, min(MAX_SAMPLES, len(cleaned)))
    print(f"[抽样] {len(sampled)} 条 (seed={SEED})")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in sampled:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[保存] {OUTPUT_PATH}")

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
