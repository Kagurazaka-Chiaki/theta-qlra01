from __future__ import annotations

from src.mistral_config import MistralQloraConfig
from src.schema import SyntheticDataset, TASK_SPECS


class MistralDataModule:
    def __init__(self, config: MistralQloraConfig, dataset: SyntheticDataset) -> None:
        self.config = config
        self.dataset = dataset

    def build_instruction_rows(self) -> list[dict[str, str]]:
        spec = TASK_SPECS[self.config.task]
        rows = []
        for row in self.dataset.rows:
            rows.append(
                {
                    "instruction": spec.instruction,
                    "input": f"Job advertisement:\n{row['text']}",
                    "output": f"Answer: {spec.label(row)}",
                }
            )
        return rows

    def build_training_rows(self) -> list[dict[str, str]]:
        return [
            {"text": self.format_prompt(row)}
            for row in self.build_instruction_rows()
        ]

    @staticmethod
    def format_prompt(row: dict[str, str]) -> str:
        return (
            f"<s>[INST] {row['instruction']}\n\n"
            f"{row['input']} [/INST] {row['output']} </s>"
        )

    def sample_prompt(self) -> tuple[dict, str]:
        row = self.dataset.rows[0]
        instruction_row = self.build_instruction_rows()[0]
        return row, self.format_prompt(instruction_row)
