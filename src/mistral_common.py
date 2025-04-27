from __future__ import annotations

from pathlib import Path

from src.schema import TaskName

MISTRAL_PRESET = "mistral7b"
MISTRAL_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
MISTRAL_OUTPUT_DIR = Path("outputs/mistral-qlora-demo")
MISTRAL_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
)

MISTRAL_TASK_ALIASES: dict[TaskName, str] = {
    "work_arrangement": "wa",
    "salary": "sa",
    "seniority": "se",
}
