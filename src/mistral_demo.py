from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.infer import MockExtractor
from src.mistral_config import MistralQloraConfig
from src.mistral_data import MistralDataModule
from src.schema import TASKS, SyntheticDataset

DEFAULT_DATA = Path("data/synthetic_examples.jsonl")


class MistralDemo:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    @staticmethod
    def parse_args() -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Run sanitized Mistral mock demo.")
        parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
        parser.add_argument("--task", choices=TASKS, default="work_arrangement")
        return parser.parse_args()

    def run(self) -> None:
        config = MistralQloraConfig.create(
            data_path=self.args.data_path,
            task=self.args.task,
            max_steps=0,
        )
        dataset = SyntheticDataset.load(self.args.data_path)
        row, prompt = MistralDataModule(config, dataset).sample_prompt()
        prediction = MockExtractor(self.args.task).predict_one(row)

        print(
            json.dumps(
                {
                    "model_preset": config.model_preset,
                    "model_id": config.model_id,
                    "task": self.args.task,
                    "sample_id": row["id"],
                    "prompt": prompt,
                    "mock_prediction": prediction,
                },
                indent=2,
            )
        )


def main() -> None:
    MistralDemo(MistralDemo.parse_args()).run()


if __name__ == "__main__":
    main()
