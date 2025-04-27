from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

TaskName = Literal["work_arrangement", "salary", "seniority"]
WorkArrangement = Literal["onsite", "hybrid", "remote"]
Seniority = Literal["junior", "mid", "senior"]
TASKS: tuple[TaskName, ...] = ("work_arrangement", "salary", "seniority")


@dataclass(frozen=True)
class SalaryRange:
    lower: int
    upper: int
    currency: str
    period: str

    def as_label(self) -> str:
        return f"{self.lower}-{self.upper}-{self.currency}-{self.period}"


@dataclass(frozen=True)
class JobExample:
    id: str
    text: str
    work_arrangement: WorkArrangement
    seniority: Seniority
    salary: SalaryRange
    employment_type: str
    location: str
    required_skills: tuple[str, ...]


@dataclass(frozen=True)
class TaskSpec:
    name: TaskName
    instruction: str
    labeler: Callable[[dict], str]

    def label(self, row: dict) -> str:
        return self.labeler(row)

    def training_text(self, row: dict) -> str:
        return (
            f"<s>[INST] {self.instruction}\n\n"
            f"Job advertisement:\n{row['text']} [/INST] "
            f"Answer: {self.label(row)} </s>"
        )


class SyntheticDataset:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    @classmethod
    def load(cls, path: Path) -> "SyntheticDataset":
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        return cls(rows)

    @staticmethod
    def dump(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    def labels_for(self, row: dict) -> dict[str, str]:
        return {task: TASK_SPECS[task].label(row) for task in TASKS}

    def training_texts(self, task: TaskName) -> list[dict[str, str]]:
        spec = TASK_SPECS[task]
        return [{"text": spec.training_text(row)} for row in self.rows]


def salary_label(row: dict) -> str:
    salary = row["salary"]
    return (
        f"{salary['lower']}-{salary['upper']}-"
        f"{salary['currency']}-{salary['period']}"
    )


def work_arrangement_label(row: dict) -> str:
    return row["work_arrangement"]


def seniority_label(row: dict) -> str:
    return row["seniority"]


class TaskRegistry:
    def __init__(self) -> None:
        self._tasks: dict[TaskName, TaskSpec] = {
            "work_arrangement": TaskSpec(
                name="work_arrangement",
                instruction="Classify the work arrangement as onsite, hybrid, or remote.",
                labeler=work_arrangement_label,
            ),
            "salary": TaskSpec(
                name="salary",
                instruction="Extract the salary range as lower-upper-currency-period.",
                labeler=salary_label,
            ),
            "seniority": TaskSpec(
                name="seniority",
                instruction="Classify the role seniority as junior, mid, or senior.",
                labeler=seniority_label,
            ),
        }

    def __getitem__(self, task: TaskName) -> TaskSpec:
        return self._tasks[task]

    def names(self) -> tuple[TaskName, ...]:
        return TASKS


TASK_SPECS = TaskRegistry()


def load_jsonl(path: Path) -> list[dict]:
    return SyntheticDataset.load(path).rows


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    SyntheticDataset.dump(path, rows)


def labels_for(row: dict) -> dict[str, str]:
    return SyntheticDataset([]).labels_for(row)


def instruction_for(task: TaskName) -> str:
    return TASK_SPECS[task].instruction


def format_training_text(row: dict, task: TaskName) -> str:
    return TASK_SPECS[task].training_text(row)
