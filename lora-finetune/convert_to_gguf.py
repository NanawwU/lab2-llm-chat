#!/usr/bin/env python3
"""
LoRA adapter → GGUF adapter 转换
按老师 llama.cpp/convert_lora_to_gguf.py 的思路：
1. 加载 HF 基座（获取架构信息和 tensor 名称映射）
2. 加载 PEFT safetensors adapter
3. 把 adapter tensor 名映射成 GGUF 格式
4. 用 gguf 包写 GGUF 文件（仅 adapter 增量）
"""
import os, json, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse
import numpy as np
import torch
from safetensors import safe_open

import gguf

# tensor 名映射: HF → GGUF 格式
# Qwen2: q_proj → model.layers.{n}.self_attn.q_proj.weight
# GGUF: q_proj.weight → blk.{n}.attn_q.weight
HF_TO_GGUF_MAP = {
    "q_proj.weight": "attn_q.weight",
    "k_proj.weight": "attn_k.weight",
    "v_proj.weight": "attn_v.weight",
    "o_proj.weight": "attn_output.weight",
    "gate_proj.weight": "ffn_gate.weight",
    "up_proj.weight": "ffn_up.weight",
    "down_proj.weight": "ffn_down.weight",
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="HF 基座目录 (Qwen3.5-0.8B-hf)")
    p.add_argument("--lora", required=True, help="PEFT adapter 目录")
    p.add_argument("--outfile", required=True, help="输出 GGUF 文件路径")
    p.add_argument("--outtype", default="f16", choices=["f16", "f32", "bf16"])
    return p.parse_args()

def quantize_np(arr: np.ndarray, outtype: str):
    """把 adapter float32 tensor 转成目标类型"""
    if outtype == "f16":
        return arr.astype(np.float16)
    elif outtype == "f32":
        return arr.astype(np.float32)
    elif outtype == "bf16":
        return arr.astype(np.float32)  # GGUF bf16 需要特殊处理，退回 f32
    return arr

def get_gguf_dtype(outtype: str):
    if outtype == "f16":
        return gguf.GGML_TENSOR_TYPE_F16
    elif outtype == "f32":
        return gguf.GGML_TENSOR_TYPE_F32
    return gguf.GGML_TENSOR_TYPE_F16

def main():
    args = parse_args()
    print(f"=== LoRA Adapter → GGUF 转换 ===")
    print(f"  基座: {args.base}")
    print(f"  LoRA: {args.lora}")
    print(f"  输出: {args.outfile}")
    print(f"  类型: {args.outtype}")
    
    # 读取 adapter 配置
    adapter_cfg = json.load(open(f"{args.lora}/adapter_config.json"))
    r = adapter_cfg.get("r", 16)
    lora_alpha = adapter_cfg.get("lora_alpha", 32)
    scaling = lora_alpha / r
    print(f"  LoRA r={r}, alpha={lora_alpha}, scaling={scaling}")
    
    # 读取基座 config 获取层信息
    base_cfg = json.load(open(f"{args.base}/config.json"))
    num_layers = base_cfg.get("num_hidden_layers", 24)
    print(f"  基座 num_layers={num_layers}")
    
    # 读取 adapter safetensors
    st_path = f"{args.lora}/adapter_model.safetensors"
    print(f"\n=== 读取 adapter: {st_path} ===")
    tensors = {}
    with safe_open(st_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key).numpy().astype(np.float32)
            tensors[key] = tensor
            print(f"  {key}: {tensor.shape}, dtype={tensor.dtype}")
    
    # GGUF 写出
    print(f"\n=== 写入 GGUF ===")
    gguf_dtype = get_gguf_dtype(args.outtype)
    out = gguf.GGUFWriter(args.outfile, gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH_QWEN2])
    
    # 元数据
    out.add_string(gguf.GGUF_METADATA_NAME, "qwen3.5-0.8b-lora")
    out.add_string(gguf.GGUF_METADATA_DESCRIPTION, f"LoRA adapter r={r} alpha={lora_alpha}")
    out.add_uint32(gguf.GGUF_METADATA_LORA_R, r)
    out.add_uint32(gguf.GGUF_METADATA_LORA_ALPHA, lora_alpha)
    
    # 写入每个 adapter tensor
    written = 0
    for key, arr in tensors.items():
        # HF 名 → 层号 + 投影类型
        # e.g. "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
        parts = key.replace("base_model.model.", "").split(".")
        # 找到 "layers.{n}"
        layer_idx = None
        proj_type = None  # e.g. "q_proj"
        lora_mat = None   # "lora_A" or "lora_B"
        
        for i, p in enumerate(parts):
            if p == "layers" and i+1 < len(parts):
                layer_idx = int(parts[i+1])
            if "lora_" in p:
                proj_type = parts[i-1] if i > 0 else None
                lora_mat = p  # "lora_A" or "lora_B"
        
        if layer_idx is None or proj_type is None or lora_mat is None:
            print(f"  ⚠️ 跳过（无法解析）: {key}")
            continue
        
        # 映射到 GGUF tensor 名
        hf_key = f"{proj_type}.weight"
        gguf_base = HF_TO_GGUF_MAP.get(hf_key)
        if gguf_base is None:
            print(f"  ⚠️ 跳过（无映射）: {hf_key}")
            continue
        
        # GGUF LoRA tensor 名: blk.{n}.{proj}.weight.lora_A / lora_B
        mat_suffix = lora_mat.replace("lora_", "")  # "A" or "B"
        gguf_name = f"blk.{layer_idx}.{gguf_base}.lora_{mat_suffix}"
        
        quantized = quantize_np(arr, args.outtype)
        
        out.add_tensor(gguf_name, quantized, gguf_dtype)
        written += 1
        print(f"  ✅ {gguf_name}: {quantized.shape} ({args.outtype})")
    
    out.header_to_file()
    out.kv_data_to_file()
    print(f"\n✅ GGUF 写入完成: {args.outfile}")
    print(f"   写入 tensor 数: {written}")
    size_mb = os.path.getsize(args.outfile) / 1024 / 1024
    print(f"   文件大小: {size_mb:.1f} MB")

if __name__ == "__main__":
    main()
