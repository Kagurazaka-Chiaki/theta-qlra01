from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.infer import MockExtractor
from src.schema import TASK_SPECS, TaskName


@dataclass(frozen=True)
class RequestConfig:
    provider: str
    model: str = "mock"
    endpoint: str = ""
    timeout: float = 30.0
    max_tokens: int = 64
    temperature: float = 0.0
    disable_thinking: bool = False


@dataclass(frozen=True)
class ProviderResult:
    prediction: str
    raw_text: str
    provider_name: str
    model_name: str
    evaluation_mode: str


class PredictionProvider:
    provider_name = "base"
    evaluation_mode = "base"

    def __init__(self, config: RequestConfig) -> None:
        self.config = config

    def predict(self, row: dict, task: TaskName) -> ProviderResult:
        raise NotImplementedError


class MockProvider(PredictionProvider):
    provider_name = "mock"
    evaluation_mode = "sanitized_mock"

    def predict(self, row: dict, task: TaskName) -> ProviderResult:
        prediction = MockExtractor(task).predict_one(row)
        return ProviderResult(
            prediction=prediction,
            raw_text=prediction,
            provider_name=self.provider_name,
            model_name=self.config.model,
            evaluation_mode=self.evaluation_mode,
        )


class CustomProvider(PredictionProvider):
    provider_name = "custom"
    evaluation_mode = "local_openai_compatible"

    def predict(self, row: dict, task: TaskName) -> ProviderResult:
        if not self.config.endpoint:
            raise ValueError("--endpoint is required for --provider custom.")

        payload = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only the final label. Do not explain.",
                },
                {"role": "user", "content": self.prompt(row, task)},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        request = urllib.request.Request(
            f"{self.config.endpoint.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Custom provider request failed: {exc}") from exc

        raw_text = body["choices"][0]["message"].get("content", "")
        prediction = self.normalize(task, raw_text)
        return ProviderResult(
            prediction=prediction,
            raw_text=raw_text,
            provider_name=self.provider_name,
            model_name=self.config.model,
            evaluation_mode=self.evaluation_mode,
        )

    @staticmethod
    def prompt(row: dict, task: TaskName) -> str:
        return (
            f"{TASK_SPECS[task].instruction}\n\n"
            f"Job advertisement:\n{row['text']}\n\n"
            "Return only the answer."
        )

    @staticmethod
    def normalize(task: TaskName, text: str) -> str:
        value = text.strip().strip("\"'`")
        if value.lower().startswith("answer:"):
            value = value.split(":", 1)[1].strip()
        if task == "work_arrangement":
            lowered = value.lower()
            for label in ("onsite", "hybrid", "remote"):
                if label in lowered:
                    return label
        if task == "seniority":
            lowered = value.lower()
            if "junior" in lowered or "entry" in lowered:
                return "junior"
            if "senior" in lowered or "lead" in lowered:
                return "senior"
            if "mid" in lowered or "intermediate" in lowered:
                return "mid"
        if task == "salary":
            match = re.search(
                r"[\d,]+\s*-\s*[\d,]+\s*-\s*[A-Za-z]{3}\s*-\s*[A-Za-z]+",
                value,
            )
            if match:
                lower, upper, currency, period = re.sub(
                    r"\s+", "", match.group(0)
                ).split("-", 3)
                period_map = {
                    "year": "annual",
                    "yearly": "annual",
                    "annually": "annual",
                    "hour": "hourly",
                    "day": "daily",
                    "month": "monthly",
                }
                normalized_period = period_map.get(period.lower(), period.lower())
                return (
                    f"{lower.replace(',', '')}-{upper.replace(',', '')}-"
                    f"{currency.upper()}-{normalized_period}"
                )
        return value


class OpenAIProvider(PredictionProvider):
    provider_name = "openai"
    evaluation_mode = "placeholder"

    def predict(self, row: dict, task: TaskName) -> ProviderResult:
        raise NotImplementedError(
            "OpenAI provider is a public placeholder; use --provider mock."
        )


class DeepSeekProvider(PredictionProvider):
    provider_name = "deepseek"
    evaluation_mode = "placeholder"

    def predict(self, row: dict, task: TaskName) -> ProviderResult:
        raise NotImplementedError(
            "DeepSeek provider is a public placeholder; use --provider mock."
        )


def build_provider(config: RequestConfig) -> PredictionProvider:
    if config.provider == "mock":
        return MockProvider(config)
    if config.provider == "custom":
        return CustomProvider(config)
    if config.provider == "openai":
        return OpenAIProvider(config)
    if config.provider == "deepseek":
        return DeepSeekProvider(config)
    raise ValueError(f"Unknown provider: {config.provider}")
