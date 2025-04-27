from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.schema import TASKS, SyntheticDataset, TaskName

DEFAULT_DATA = Path("data/synthetic_examples.jsonl")


class MockExtractor:
    def __init__(self, task: TaskName) -> None:
        self.task = task

    def predict_one(self, row: dict) -> str:
        dataset = SyntheticDataset([])
        return dataset.labels_for(row)[self.task]

    def predict_many(self, rows: list[dict]) -> list[dict]:
        return [
            {
                "id": row["id"],
                "task": self.task,
                "prediction": self.predict_one(row),
            }
            for row in rows
        ]


class InferenceApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.extractor = MockExtractor(args.task)

    @staticmethod
    def parse_args() -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Run deterministic mock inference.")
        parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
        parser.add_argument("--task", choices=TASKS, default="work_arrangement")
        parser.add_argument("--output-path", type=Path)
        return parser.parse_args()

    def run(self) -> None:
        dataset = SyntheticDataset.load(self.args.data_path)
        predictions = self.extractor.predict_many(dataset.rows)

        if self.args.output_path:
            self.args.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.args.output_path.open("w", encoding="utf-8") as handle:
                for item in predictions:
                    handle.write(json.dumps(item, sort_keys=True) + "\n")

        print(json.dumps({"task": self.args.task, "predictions": predictions}, indent=2))


def mock_predict(row: dict, task: TaskName) -> str:
    return MockExtractor(task).predict_one(row)


def predict_rows(rows: list[dict], task: TaskName) -> list[dict]:
    return MockExtractor(task).predict_many(rows)


def main() -> None:
    InferenceApp(InferenceApp.parse_args()).run()


if __name__ == "__main__":
    main()
