# LLM QLoRA 职位信息抽取、分类与预测

## 概览

这个仓库是从 COMP6713 课程项目的 LLM 职位信息抽取与预测工作流整理出来的公开脱敏版本。原项目还包含 LLM API evaluation 和 GPT-2 baseline 等路线；这里不复刻那些部分，只整理 Mistral/Qwen QLoRA 这条可公开展示的工程结构，并只使用重新编写的合成职位样例。

训练入口保留 4-bit quantization、PEFT LoRA 和 `trl.SFTTrainer` 这条路线。`mistral7b` preset 对应公开模型 `mistralai/Mistral-7B-Instruct-v0.3`；`qwen7b` preset 使用 `Qwen/Qwen2.5-7B-Instruct`，作为同一流程下的可替换 base model。这个仓库不包含原项目数据、私有 prompt、adapter、checkpoint 或实验结果。

## 当前内容

- 合成职位样例，覆盖 work arrangement、salary、seniority 三个抽取/预测任务。
- 默认 mock inference，不需要 API key、模型权重或外部服务。
- provider-based LLM 评估框架，公开版默认只启用 mock provider。
- `src.evaluate` 可按任务评估，也可按 Mistral/Qwen 两个 QLoRA preset 评估。
- Mistral 7B 和 Qwen 7B 两个 QLoRA 训练 preset，默认支持安全 `--dry-run`。
- Mistral 7B 路径按原项目思路拆成 common/config/data/model/demo 几层。
- 一个无输出、未执行的 workflow notebook，只说明 synthetic workflow。

## 有意排除什么

这里不放真实职位文本、私有标签、专有数据集、API key、checkpoint、adapter、cached model output、私有报告或截图。这个 repo 是公开演示，不声称复现原项目的指标。

## 仓库结构

```text
theta-qlra01/
├── README.md
├── pyproject.toml
├── .gitignore
├── .env.example
├── data/
│   ├── synthetic_examples.jsonl
│   └── synthetic_labels.jsonl
├── notebooks/
│   └── workflow.ipynb
├── src/
│   ├── __init__.py
│   ├── evaluate.py
│   ├── infer.py
│   ├── mistral_common.py
│   ├── mistral_config.py
│   ├── mistral_data.py
│   ├── mistral_demo.py
│   ├── mistral_model.py
│   ├── provider.py
│   ├── schema.py
│   └── train_qlora.py
└── outputs/
    └── .gitkeep
```

## 环境配置

默认轻量环境：

```powershell
uv sync
```

默认 mock inference/evaluation 只依赖 Python 标准库。真实训练依赖放在 optional extra：

```powershell
uv sync --extra train
```

`pyproject.toml` 按 uv 官方 PyTorch 配置方式指定了 CUDA 12.6 的 PyTorch index：

```toml
[tool.uv.sources]
torch = [
    { index = "pytorch-cu126", extra = "train", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
]

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true
```

本仓库默认不维护 `requirements.txt`。如果下游平台需要，可以从 `pyproject.toml`/`uv.lock` 导出。

## 运行 Mock Inference

```powershell
uv run python -m src.infer
```

指定任务：

```powershell
uv run python -m src.infer --task salary
uv run python -m src.infer --task seniority
```

## LLM 评估框架

```powershell
uv run python -m src.evaluate --provider mock --target task
```

指定任务：

```powershell
uv run python -m src.evaluate --provider mock --target task --task salary
```

对 Mistral/Qwen 两个 QLoRA preset 做脱敏评估：

```powershell
uv run python -m src.evaluate --provider mock --target all
uv run python -m src.evaluate --provider mock --target mistral7b --task salary
```

这里的 evaluation 只用于验证 demo wiring。它基于 synthetic data 和 provider prediction 检查任务评估、provider metadata、Mistral/Qwen preset 输出结构，不代表私有项目真实指标。

`src.provider` 提供四类 provider：

- `mock`：默认公开路径，不请求 API。
- `custom`：面向本地 OpenAI-compatible 服务，例如 llama.cpp。
- `openai` / `deepseek`：占位接口，公开版不实现真实 API，不读取 `.env`。

本地 llama.cpp 示例：

```powershell
uv run python -m src.evaluate --provider custom --target qwen7b --task salary --endpoint http://127.0.0.1:8080/v1 --model local-model --disable-thinking
```

这里的 `--target qwen7b` / `--target mistral7b` 表示按哪个 QLoRA preset 记录 `model_id` 和 `adapter_dir`；`--provider custom` 表示实际预测来自本地模型服务。如果本地服务加载的是你导出的微调模型，就可以用同一套 evaluation 输出评估它。

## 可选 Mistral 7B / Qwen 7B QLoRA 训练

默认 dry-run 使用 `qwen7b` preset：

```powershell
uv run python -m src.train_qlora --dry-run
```

也可以 dry-run Mistral 7B preset：

```powershell
uv run python -m src.train_qlora --model-preset mistral7b --dry-run
```

dry-run 会读取合成数据并打印计划使用的 QLoRA 配置：4-bit NF4 quantization、PEFT LoRA、model-specific target modules、`trl.SFTTrainer`。

这里的训练代码只使用合成数据，不包含 Mistral 或 Qwen 的私有 adapter、checkpoint、权重或训练数据。

Mistral mock demo 只格式化合成样例并调用 deterministic mock extractor，不加载真实模型：

```powershell
uv run python -m src.mistral_demo
```

真实训练需要安装训练依赖：

```powershell
uv sync --extra train
uv run python -m src.train_qlora --max-steps 10
```

真实训练可能下载模型权重，并需要合适的 GPU。它不是默认验收路径的一部分。

## 数据与隐私说明

`data/` 中的所有样例都是虚构内容，从零编写。仓库不包含 COMP6713 原始项目数据、真实职位、真实公司名、真实薪资记录、私有标注、私有 prompt、cached responses、checkpoints、adapters 或受限项目材料。

## 局限

- Mock inference 是 deterministic 且 label-backed。
- Evaluation 只验证合成数据上的流程连通性。
- Notebook 故意保持无输出，降低误泄漏风险。
- 不报告性能数字，因为本仓库不复现私有实验。
