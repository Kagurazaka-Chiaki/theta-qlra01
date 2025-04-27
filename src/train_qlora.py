from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.mistral_common import (
    MISTRAL_MODEL_ID,
    MISTRAL_OUTPUT_DIR,
    MISTRAL_TARGET_MODULES,
)
from src.mistral_config import MistralQloraConfig
from src.mistral_data import MistralDataModule
from src.mistral_model import MistralQloraModel
from src.schema import TASKS, SyntheticDataset, TaskName

DEFAULT_PRESET = "qwen7b"
DEFAULT_DATA = Path("data/synthetic_examples.jsonl")
QWEN_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass(frozen=True)
class ModelPreset:
    name: str
    model_id: str
    output_dir: Path
    target_modules: tuple[str, ...]


MODEL_PRESETS = {
    "qwen7b": ModelPreset(
        name="qwen7b",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        output_dir=Path("outputs/qwen-qlora-demo"),
        target_modules=tuple(QWEN_TARGET_MODULES),
    ),
    "mistral7b": ModelPreset(
        name="mistral7b",
        model_id=MISTRAL_MODEL_ID,
        output_dir=MISTRAL_OUTPUT_DIR,
        target_modules=MISTRAL_TARGET_MODULES,
    ),
}


@dataclass(frozen=True)
class QloraConfig:
    model_preset: str
    model_id: str
    data_path: Path
    output_dir: Path
    max_steps: int
    task: TaskName
    target_modules: tuple[str, ...]

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "QloraConfig":
        preset = MODEL_PRESETS[args.model_preset]
        return cls(
            model_preset=preset.name,
            model_id=args.model_id or preset.model_id,
            data_path=args.data_path,
            output_dir=args.output_dir or preset.output_dir,
            max_steps=args.max_steps,
            task=args.task,
            target_modules=preset.target_modules,
        )


class QloraTrainer:
    def __init__(self, config: QloraConfig, dataset: SyntheticDataset) -> None:
        self.config = config
        self.dataset = dataset

    def build_training_rows(self) -> list[dict[str, str]]:
        return self.dataset.training_texts(self.config.task)

    def plan(self) -> dict:
        return {
            "model_preset": self.config.model_preset,
            "model_id": self.config.model_id,
            "data_path": str(self.config.data_path),
            "output_dir": str(self.config.output_dir),
            "task": self.config.task,
            "max_steps": self.config.max_steps,
            "training_rows": len(self.dataset.rows),
            "quantization": {
                "load_in_4bit": True,
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "bfloat16",
            },
            "lora": {
                "r": 8,
                "lora_alpha": 16,
                "lora_dropout": 0.1,
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "target_modules": list(self.config.target_modules),
            },
            "trainer": "trl.SFTTrainer",
        }

    def dry_run(self) -> None:
        print(json.dumps({"dry_run": True, "plan": self.plan()}, indent=2))

    def train(self) -> None:
        try:
            import torch
            from datasets import Dataset
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers import BitsAndBytesConfig, TrainingArguments
            from trl.trainer.sft_trainer import SFTTrainer
        except ImportError as exc:
            raise SystemExit(
                "Training dependencies are missing. Install with: uv sync --extra train"
            ) from exc

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(self.config.target_modules),
        )

        model: Any = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        model.config.use_cache = False
        model.config.pretraining_tp = 1

        tokenizer: Any = AutoTokenizer.from_pretrained(self.config.model_id)
        tokenizer.pad_token = tokenizer.eos_token

        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config)
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.gradient_checkpointing_enable()

        training_args_kwargs: dict[str, Any] = {
            "output_dir": str(self.config.output_dir),
            "num_train_epochs": 1,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "optim": "paged_adamw_8bit",
            "save_steps": 5,
            "logging_steps": 1,
            "learning_rate": 2e-4,
            "weight_decay": 0.001,
            "fp16": False,
            "bf16": False,
            "max_grad_norm": 0.3,
            "max_steps": self.config.max_steps,
            "warmup_ratio": 0.03,
            "group_by_length": True,
            "lr_scheduler_type": "linear",
            "report_to": [],
            "seed": 42,
        }
        training_args = TrainingArguments(**training_args_kwargs)

        dataset = Dataset.from_list(self.build_training_rows())
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            args=training_args,
            peft_config=lora_config,
        )
        trainer.train()
        trainer.save_model(str(self.config.output_dir))
        tokenizer.save_pretrained(str(self.config.output_dir))


class MistralQloraApp:
    def __init__(self, config: MistralQloraConfig, dataset: SyntheticDataset) -> None:
        self.config = config
        self.data = MistralDataModule(config, dataset)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "MistralQloraApp":
        config = MistralQloraConfig.create(
            data_path=args.data_path,
            task=args.task,
            max_steps=args.max_steps,
            model_id=args.model_id,
            output_dir=args.output_dir,
        )
        return cls(config, SyntheticDataset.load(config.data_path))

    def dry_run(self) -> None:
        plan = self.config.plan(len(self.data.build_training_rows()))
        print(json.dumps({"dry_run": True, "plan": plan}, indent=2))

    def train(self) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        MistralQloraModel(self.config, self.data).train()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or dry-run sanitized QLoRA.")
    parser.add_argument(
        "--model-preset",
        choices=tuple(MODEL_PRESETS),
        default=DEFAULT_PRESET,
        help="Use qwen7b for the public replacement model or mistral7b for the Mistral 7B path.",
    )
    parser.add_argument("--model-id")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--task", choices=TASKS, default="work_arrangement")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model_preset == "mistral7b":
        app = MistralQloraApp.from_args(args)
        if args.dry_run:
            app.dry_run()
            return
        app.train()
        return

    config = QloraConfig.from_args(args)
    dataset = SyntheticDataset.load(config.data_path)
    trainer = QloraTrainer(config, dataset)

    if args.dry_run:
        trainer.dry_run()
        return

    config.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.train()


if __name__ == "__main__":
    main()
