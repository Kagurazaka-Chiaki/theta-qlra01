from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.mistral_common import (
    MISTRAL_MODEL_ID,
    MISTRAL_OUTPUT_DIR,
    MISTRAL_PRESET,
    MISTRAL_TASK_ALIASES,
    MISTRAL_TARGET_MODULES,
)
from src.schema import TaskName


@dataclass(frozen=True)
class MistralQloraConfig:
    model_preset: str
    model_id: str
    data_path: Path
    output_dir: Path
    max_steps: int
    task: TaskName
    target_modules: tuple[str, ...] = MISTRAL_TARGET_MODULES

    @classmethod
    def create(
        cls,
        *,
        data_path: Path,
        task: TaskName,
        max_steps: int,
        model_id: str | None = None,
        output_dir: Path | None = None,
    ) -> "MistralQloraConfig":
        return cls(
            model_preset=MISTRAL_PRESET,
            model_id=model_id or MISTRAL_MODEL_ID,
            data_path=data_path,
            output_dir=output_dir or MISTRAL_OUTPUT_DIR,
            max_steps=max_steps,
            task=task,
        )

    def quantization_plan(self) -> dict[str, object]:
        return {
            "load_in_4bit": True,
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16",
        }

    def lora_plan(self) -> dict[str, object]:
        return {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": list(self.target_modules),
        }

    def plan(self, training_rows: int) -> dict[str, object]:
        return {
            "model_preset": self.model_preset,
            "model_id": self.model_id,
            "data_path": str(self.data_path),
            "output_dir": str(self.output_dir),
            "task": self.task,
            "task_alias": MISTRAL_TASK_ALIASES[self.task],
            "max_steps": self.max_steps,
            "training_rows": training_rows,
            "quantization": self.quantization_plan(),
            "lora": self.lora_plan(),
            "trainer": "trl.SFTTrainer",
        }

    def build_bnb_config(self, torch, bits_and_bytes_config):
        return bits_and_bytes_config(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    def build_lora_config(self, lora_config):
        return lora_config(**self.lora_plan())

    def build_training_args(self, training_arguments):
        return training_arguments(
            output_dir=str(self.output_dir),
            num_train_epochs=1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            optim="paged_adamw_8bit",
            save_steps=5,
            logging_steps=1,
            learning_rate=2e-4,
            weight_decay=0.001,
            fp16=False,
            bf16=False,
            max_grad_norm=0.3,
            max_steps=self.max_steps,
            warmup_ratio=0.03,
            group_by_length=True,
            lr_scheduler_type="linear",
            report_to=[],
            seed=42,
        )
