#!/usr/bin/env python3
"""
LoRA 微调效果对比验证脚本
基座(Q4_K_M via llama-server) vs 微调后(HF + PEFT)
"""
import os, json, time, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ========= 路径 =========
BASE_HF = "models/Qwen3.5-0.8B-hf"
ADAPTER = "lora-finetune/output/lora-adapter"
LLAMA_URL = "http://localhost:8080/v1/chat/completions"
OUT = "lora-finetune/output/verify_result.json"

# ========= 测试题 =========
TEST_CASES = [
    {
        "cat": "身份人设",
        "q": "你好，请用一句话介绍你自己。",
        "sys": "你是一个乐于助人的中文 AI 助手，回答要简洁准确。",
    },
    {
        "cat": "事实知识",
        "q": "水的沸点是多少？高海拔地区会有什么变化？",
        "sys": "你是一个乐于助人的中文 AI 助手，回答要简洁准确。",
    },
    {
        "cat": "代码能力",
        "q": "用 Python 写一个快速排序。",
        "sys": "你是一个乐于助人的中文 AI 助手，回答要简洁准确。",
    },
    {
        "cat": "LoRA 相关（训练数据分布）",
        "q": "什么是大模型的 LoRA 微调？",
        "sys": "你是一个乐于助人的中文 AI 助手，回答要简洁准确。",
    },
    {
        "cat": "推理能力",
        "q": "如果所有的玫瑰都是花，有些花很快会凋谢，那么能确定有些玫瑰很快会凋谢吗？",
        "sys": "你是一个乐于助人的中文 AI 助手，回答要简洁准确。",
    },
    {
        "cat": "创意写作",
        "q": "写一句描写秋天的短诗。",
        "sys": "你是一个乐于助人的中文 AI 助手，回答要简洁准确。",
    },
]

def call_llama(msgs, max_tok=200, temp=0.7):
    """调用 llama-server 基座"""
    r = requests.post(LLAMA_URL, json={
        "model": "default",
        "messages": msgs,
        "max_tokens": max_tok,
        "temperature": temp,
    }, timeout=120)
    return r.json()["choices"][0]["message"]["content"].strip()

def call_peft(tokenizer, model, msgs, max_tok=200, temp=0.7):
    """调用 PEFT 微调后模型"""
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    model.eval()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_tok,
            temperature=temp, do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()

def main():
    results = []

    print("=" * 70)
    print("🔬 LoRA 微调效果验证")
    print("=" * 70)

    # ---- Part 1: 基座 (via llama-server) ----
    print("\n【Part 1】基座模型 (Q4_K_M GGUF via llama-server)")
    print("-" * 50)
    for i, t in enumerate(TEST_CASES, 1):
        msgs = [
            {"role": "system", "content": t["sys"]},
            {"role": "user", "content": t["q"]},
        ]
        t0 = time.time()
        ans = call_llama(msgs)
        elapsed = time.time() - t0
        print(f"\n  [{t['cat']}] Q{i}: {t['q'][:40]}...")
        print(f"  基座: {ans[:150]}")
        results.append({"cat": t["cat"], "q": t["q"], "sys": t["sys"],
                        "base": ans, "lora": None, "base_time": round(elapsed, 1)})

    # ---- Part 2: +LoRA (via PEFT) ----
    print("\n\n【Part 2】基座 + LoRA adapter (via PEFT)")
    print("-" * 50)
    print("加载 HF 基座 + LoRA adapter...")
    tok = AutoTokenizer.from_pretrained(BASE_HF, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_HF, dtype=torch.float32, trust_remote_code=True
    )
    lora_model = PeftModel.from_pretrained(base_model, ADAPTER)
    print("✅ LoRA adapter 已挂载\n")

    for i, t in enumerate(TEST_CASES, 1):
        msgs = [
            {"role": "system", "content": t["sys"]},
            {"role": "user", "content": t["q"]},
        ]
        t0 = time.time()
        ans = call_peft(tok, lora_model, msgs)
        elapsed = time.time() - t0
        print(f"\n  [{t['cat']}] Q{i}: {t['q'][:40]}...")
        print(f"  微调: {ans[:150]}")
        results[i-1]["lora"] = ans
        results[i-1]["lora_time"] = round(elapsed, 1)

    # ---- Part 3: 对比汇总 ----
    print("\n\n" + "=" * 70)
    print("📊 对比汇总")
    print("=" * 70)

    for i, r in enumerate(results, 1):
        print(f"\n{'─'*60}")
        print(f"【测试 {i} · {r['cat']}】")
        print(f"问题: {r['q']}")
        print(f"{'─'*40}")
        base = r['base'].replace('\n', ' ')
        lora = r['lora'].replace('\n', ' ')
        print(f"  基座模型 ({r['base_time']}s):")
        print(f"    {base[:200]}")
        print(f"\n  +LoRA 微调后 ({r['lora_time']}s):")
        print(f"    {lora[:200]}")

    # 保存完整结果
    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": "Qwen3.5-0.8B-Q4_K_M (llama-server)",
        "lora_model": "Qwen3.5-0.8B + LoRA r=8, 1 epoch, 500 samples",
        "test_cases": results,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n\n💾 完整结果已保存: {OUT}")

if __name__ == "__main__":
    main()
