from __future__ import annotations

from typing import Any

from src.mistral_config import MistralQloraConfig
from src.mistral_data import MistralDataModule


class MistralQloraModel:
    def __init__(self, config: MistralQloraConfig, data: MistralDataModule) -> None:
        self.config = config
        self.data = data

    def train(self) -> None:
        try:
            import torch
            from datasets import Dataset
            from peft import get_peft_model, prepare_model_for_kbit_training
            from peft import LoraConfig
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers import BitsAndBytesConfig, TrainingArguments
            from trl.trainer.sft_trainer import SFTTrainer
        except ImportError as exc:
            raise SystemExit(
                "Training dependencies are missing. Install with: uv sync --extra train"
            ) from exc

        bnb_config = self.config.build_bnb_config(torch, BitsAndBytesConfig)
        lora_config = self.config.build_lora_config(LoraConfig)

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

        trainer = SFTTrainer(
            model=model,
            train_dataset=Dataset.from_list(self.data.build_training_rows()),
            args=self.config.build_training_args(TrainingArguments),
            peft_config=lora_config,
        )
        trainer.train()
        trainer.save_model(str(self.config.output_dir))
        tokenizer.save_pretrained(str(self.config.output_dir))
