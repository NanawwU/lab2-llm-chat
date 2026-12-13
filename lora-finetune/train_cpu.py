#!/usr/bin/env python3
"""
LoRA 微调 — CPU/MPS 双模式，NaN 自动保护
"""
import os, json, torch, random, time, sys, signal
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 防止管道断导致崩溃
def _pipe_handler(signum, frame):
    pass
signal.signal(signal.SIGPIPE, _pipe_handler)

# 把 stderr 重定向到 T7 日志（stdout 保持给外部 tee）
LOG_DIR = "/Volumes/T7/lora-training/logs"
os.makedirs(LOG_DIR, exist_ok=True)
_log_fh = open(os.path.join(LOG_DIR, "train_round2.log"), "a", buffering=1)

class _SafeWriter:
    def __init__(self, fh): self.fh = fh
    def write(self, s):
        try: self.fh.write(s); self.fh.flush()
        except (BrokenPipeError, OSError, ValueError): pass
    def flush(self):
        try: self.fh.flush()
        except (BrokenPipeError, OSError, ValueError): pass

sys.stdout = _SafeWriter(sys.stdout)
sys.stderr = _SafeWriter(_log_fh)

import numpy as np
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

# ======= 选择设备 =======
FORCE_CPU = True  # MPS 数值不稳定，强制 CPU
DEVICE = torch.device("cpu") if FORCE_CPU else torch.device("mps" if torch.backends.mps.is_available() else "cpu")

BASE = "../models/Qwen3.5-0.8B-hf"
DATA = "data/public_chat.jsonl"
OUT = "/Volumes/T7/lora-training/output/lora-adapter"

# ======= 超参数（更保守）=======
EPOCHS = 2          # 2 epochs 让人设样本学牢
BATCH_SIZE = 2
LR = 1e-5           # 稍高学习率（人设样本需要更强信号）
RANK = 8
ALPHA = 8
MAX_LEN = 256       # 缩短序列
MAX_GRAD_NORM = 0.3
WARMUP_STEPS = 10
SEED = 42

def format_example(example, tokenizer):
    msgs = example["messages"]
    full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    enc = tokenizer(full_text, max_length=MAX_LEN, truncation=True, padding="max_length",
                   return_tensors="pt")
    input_ids = enc["input_ids"].squeeze(0).to(torch.long)
    attention_mask = enc["attention_mask"].squeeze(0).to(torch.long)
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    # 检查是否有有效 label（不全是 -100）
    if (labels != -100).sum() < 10:
        return None
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

def load_data(max_samples=1000):  # 加载全部 520 条
    samples = []
    with open(DATA) as f:
        for line in f:
            if line.strip(): samples.append(json.loads(line))
    random.seed(SEED)
    samples = random.sample(samples, min(max_samples, len(samples)))
    print(f"[数据] 原始 {len(samples)} 条 (含 20 条人设样本)")
    return samples

def main():
    print("=" * 60)
    print("LoRA 微调 — Qwen3.5-0.8B + Alpaca-zh")
    print(f"设备: {DEVICE}")
    print(f"超参: lr={LR}, rank={RANK}, bs={BATCH_SIZE}, max_len={MAX_LEN}, epochs={EPOCHS}")
    print("=" * 60)

    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.float32, trust_remote_code=True, low_cpu_mem_usage=True
    )
    model = model.to(DEVICE)
    print(f"✅ 模型已加载")

    lora_cfg = LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=0.0,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                       "gate_proj","up_proj","down_proj"],
        task_type=TaskType.CAUSAL_LM, bias="none"
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 数据
    raw = load_data()
    formatted = []
    for s in raw:
        f = format_example(s, tok)
        if f is not None: formatted.append(f)
    dataset = Dataset.from_list(formatted)
    print(f"[数据] 有效样本 {len(formatted)} 条")

    def collate(batch):
        result = {}
        for k in ["input_ids", "attention_mask", "labels"]:
            tensors = []
            for item in batch:
                v = item[k]
                if isinstance(v, list): v = torch.tensor(v, dtype=torch.long)
                tensors.append(v)
            result[k] = torch.stack(tensors)
        return result

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate, drop_last=False, num_workers=0
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    total_steps = len(loader) * EPOCHS

    def get_lr(step):
        if step < WARMUP_STEPS:
            return LR * (step + 1) / WARMUP_STEPS
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return LR * 0.5 * (1 + np.cos(np.pi * progress))

    model.train()
    step = 0
    skip_count = 0
    t0 = time.time()
    losses = []

    for epoch in range(EPOCHS):
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            
            lr = get_lr(step)
            for pg in optimizer.param_groups: pg["lr"] = lr

            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                use_cache=False,
            )
            loss = outputs.loss

            # NaN 检查
            if not torch.isfinite(loss):
                print(f"  ⚠️ Step {step}: loss={loss.item()}, 跳过")
                skip_count += 1
                continue

            loss.backward()

            # 梯度 NaN 检查
            has_nan_grad = False
            for p in trainable:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    has_nan_grad = True
                    break
            
            if has_nan_grad:
                print(f"  ⚠️ Step {step}: 梯度 NaN, 跳过更新")
                skip_count += 1
                optimizer.zero_grad()
                continue

            total_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
            optimizer.step()

            step += 1
            losses.append(loss.item())

            # 每 100 步保存 checkpoint
            if step % 100 == 0:
                ckpt_dir = f"{OUT}-ckpt-{step}"
                try:
                    model.save_pretrained(ckpt_dir)
                    print(f"  💾 Checkpoint 保存: {ckpt_dir}")
                    # 验证
                    if os.path.exists(os.path.join(ckpt_dir, "adapter_model.safetensors")):
                        fsize = os.path.getsize(os.path.join(ckpt_dir, "adapter_model.safetensors"))
                        print(f"     ✅ 验证通过 ({fsize/1024/1024:.1f} MB)")
                    else:
                        print(f"     ⚠️ 未找到 adapter_model.safetensors!")
                except Exception as e:
                    import traceback
                    print(f"  ❌ Checkpoint 保存失败: {e}")
                    traceback.print_exc()

            if step % 20 == 1:
                elapsed = time.time() - t0
                avg = np.mean(losses[-20:])
                eta = elapsed / step * (total_steps - step)
                print(f"Step {step}/{total_steps} | Loss={loss.item():.4f}(avg={avg:.4f}) | "
                      f"LR={lr:.2e} | GN={total_norm:.2f} | {elapsed:.0f}s | ETA {eta:.0f}s")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"✅ 训练完成！总用时 {elapsed/60:.1f} 分钟")
    print(f"   跳过 NaN 步数: {skip_count}")
    print(f"   最终 Loss: {np.mean(losses[-20:]):.4f}")

    # 保存
    os.makedirs(OUT, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)

    # 验证权重
    from safetensors import safe_open
    st_path = f"{OUT}/adapter_model.safetensors"
    size_mb = os.path.getsize(st_path) / 1024 / 1024
    with safe_open(st_path, framework="pt") as f:
        total_nan = sum(np.isnan(f.get_tensor(k).numpy()).sum() for k in f.keys())
        total_inf = sum(np.isinf(f.get_tensor(k).numpy()).sum() for k in f.keys())
    
    print(f"📁 文件: {st_path}")
    print(f"   大小: {size_mb:.1f} MB")
    print(f"   NaN: {total_nan}, Inf: {total_inf}")
    print(f"   权重: {'✅ 有效' if total_nan == 0 and total_inf == 0 else '❌ 无效'}")

if __name__ == "__main__":
    main()
