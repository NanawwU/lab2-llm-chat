# 实验二 · TRAE IDE 构建集成 llama.cpp LLM Chat 网页系统

## 交付内容

| 文件 | 说明 |
|------|------|
| `实验报告.docx` | 完整实验报告（9 章 + 4 张截图 + 架构图 + 8 个表格） |
| `frontend/` | 前端网页（HTML + JS + CSS，纯原生无构建） |
| `lora-finetune/` | LoRA 微调核心脚本（CPU 训练 + adapter 转 GGUF） |

## 文件结构

```
Lab2_交付包_LLMChat系统/
├── 实验报告.docx
├── README.md
├── frontend/
│   ├── index.html          # 页面骨架 + Tailwind CDN + KaTeX
│   ├── chat.js             # fetch / simpleMarkdown / 计时器 / 错误处理
│   └── styles.css          # Apple Design System（深色/浅色自适应）
└── lora-finetune/
    ├── train_cpu.py                # LoRA 训练（rank=8, alpha=8, 2 epochs, CPU 模式）
    ├── prepare_public_data.py      # 520 条训练数据准备
    ├── convert_to_gguf.py         # PEFT adapter → GGUF adapter 格式转换（tensor 名映射）
    ├── verify_lora.py              # 转换后 GGUF adapter 验证
    └── data/
        └── public_chat.jsonl       # 训练数据（messages 格式）
```

## 快速启动（3 步）

### ① 启动 llama-server

```bash
# 首次安装
brew install llama.cpp

# 启动（关闭 Qwen3.5 思考模式，Metal 全层 offload）
/opt/homebrew/bin/llama-server \
  -m Qwen3.5-0.8B-Q4_K_M.gguf \
  --reasoning off -ngl 99 -t 4 -c 4096 -p 8080
```

看到 `listening on 127.0.0.1:8080` 即成功。接口为 OpenAI 兼容 `/v1/chat/completions`。

### ② 启动前端

```bash
cd frontend
python3 -m http.server 3001
```

### ③ 浏览器访问

打开 http://localhost:3001/index.html 即可对话。

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| 前端 | 原生 HTML/CSS/JS + Tailwind CDN + KaTeX | 无 npm、无构建 |
| 推理引擎 | llama-server v1.1.1 (Homebrew) | OpenAI 兼容 API |
| 基座模型 | Qwen3.5-0.8B-Q4_K_M.gguf | 508 MB, Q4_K_M 4-bit |
| 加速 | Metal + AMX (Apple Silicon) | 90 t/s, 比 CPU 快 45× |
| LoRA | PEFT r=8, alpha=8, 2 epochs | adapter 仅 6.1 MB |
| 训练 | torch float32 CPU (M3) | Loss 3.08 → 1.59 |

## 关键脚本说明

### train_cpu.py — LoRA 训练主脚本
- 强制 `FORCE_CPU=True`（MPS 在 M3 上存在数值溢出风险）
- 超参数：rank=8, alpha=8, lr=1e-5, bs=2, max_len=256
- 目标模块：q/k/v/o_proj + gate/up/down_proj
- 每 100 步保存 checkpoint，含 NaN 自动跳过保护

### convert_to_gguf.py — Adapter 转 GGUF（本次实验核心）
- 按老师 `llama.cpp/convert_lora_to_gguf.py` 思路实现
- tensor 名映射规则：
  ```
  base_model.model.model.layers.{n}.self_attn.q_proj.lora_A.weight
    → blk.{n}.attn_q.lora_A
  base_model.model.model.layers.{n}.mlp.gate_proj.lora_B.weight
    → blk.{n}.ffn_gate.lora_B
  ```
- metadata: general.type='adapter', adapter.type='lora'

## 已知问题

- 模型权重文件（.gguf）不在交付包内，需自行从 Unsloth / HuggingFace 下载
- `index.html` 中 `styles.css?v=6`、`chat.js?v=6` 版本号每次修改后递增，可强制 Chrome 刷新
- llama-server 默认已开 CORS，前端直接 fetch `localhost:8080` 无跨域问题
