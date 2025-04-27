from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from src.provider import PredictionProvider, RequestConfig, build_provider
from src.schema import TASKS, SyntheticDataset, TaskName
from src.train_qlora import MODEL_PRESETS

DEFAULT_DATA = Path("data/synthetic_examples.jsonl")
TARGETS = ("task", *MODEL_PRESETS.keys(), "all")
PROVIDERS = ("mock", "custom", "openai", "deepseek")


@dataclass(frozen=True)
class EvaluationResult:
    task: TaskName
    total: int
    correct: int
    items: list[dict]

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "total": self.total,
            "correct": self.correct,
            "exact_match": self.correct / self.total if self.total else 0.0,
            "items": self.items,
        }


class Evaluator:
    def __init__(self, dataset: SyntheticDataset, provider: PredictionProvider) -> None:
        self.dataset = dataset
        self.provider = provider

    def evaluate_task(self, task: TaskName) -> EvaluationResult:
        correct = 0
        items = []
        for row in self.dataset.rows:
            expected = self.dataset.labels_for(row)[task]
            result = self.provider.predict(row, task)
            is_correct = result.prediction == expected
            correct += int(is_correct)
            items.append(
                {
                    "id": row["id"],
                    "expected": expected,
                    "predicted": result.prediction,
                    "correct": is_correct,
                }
            )
        return EvaluationResult(
            task=task,
            total=len(self.dataset.rows),
            correct=correct,
            items=items,
        )

    def evaluate_model(self, model_preset: str, tasks: tuple[TaskName, ...]) -> dict:
        preset = MODEL_PRESETS[model_preset]
        return {
            "model_preset": preset.name,
            "model_id": preset.model_id,
            "adapter_dir": str(preset.output_dir),
            "provider_name": self.provider.provider_name,
            "provider_model": self.provider.config.model,
            "evaluation_mode": self.provider.evaluation_mode,
            "tasks": {task: self.evaluate_task(task).as_dict() for task in tasks},
        }


class EvaluationApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    @staticmethod
    def parse_args() -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Run sanitized LLM evaluation.")
        parser.add_argument("--provider", choices=PROVIDERS, required=True)
        parser.add_argument("--target", choices=TARGETS, required=True)
        parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
        parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
        parser.add_argument("--model", default="mock")
        parser.add_argument("--endpoint", default="")
        parser.add_argument("--timeout", type=float, default=30.0)
        parser.add_argument("--max-tokens", type=int, default=64)
        parser.add_argument("--temperature", type=float, default=0.0)
        parser.add_argument("--disable-thinking", action="store_true")
        parser.add_argument("--output-path", type=Path)
        return parser.parse_args()

    def run(self) -> None:
        dataset = SyntheticDataset.load(self.args.data_path)
        evaluator = Evaluator(dataset, build_provider(self.request_config()))
        tasks: tuple[TaskName, ...] = (
            TASKS if self.args.task == "all" else (self.args.task,)
        )

        if self.args.target == "task":
            result = {
                "provider": self.args.provider,
                "target": "task",
                "tasks": {
                    task: evaluator.evaluate_task(task).as_dict() for task in tasks
                },
            }
        else:
            model_names = (
                tuple(MODEL_PRESETS)
                if self.args.target == "all"
                else (self.args.target,)
            )
            result = {
                "note": "Synthetic evaluation only; not a private fine-tuning metric.",
                "provider": self.args.provider,
                "target": self.args.target,
                "models": {
                    name: evaluator.evaluate_model(name, tasks) for name in model_names
                },
            }

        if self.args.output_path:
            self.args.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.args.output_path.write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
        print(json.dumps(result, indent=2))

    def request_config(self) -> RequestConfig:
        return RequestConfig(
            provider=self.args.provider,
            model=self.args.model,
            endpoint=self.args.endpoint,
            timeout=self.args.timeout,
            max_tokens=self.args.max_tokens,
            temperature=self.args.temperature,
            disable_thinking=self.args.disable_thinking,
        )


def evaluate_task(rows: list[dict], task: TaskName) -> dict:
    provider = build_provider(RequestConfig(provider="mock"))
    return Evaluator(SyntheticDataset(rows), provider).evaluate_task(task).as_dict()


def main() -> None:
    EvaluationApp(EvaluationApp.parse_args()).run()


if __name__ == "__main__":
    main()
