"""Minimal chat-model interface, so nodes can be tested without network calls."""

from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int


class LLM(Protocol):
    def complete(self, system: str, user: str) -> LLMResponse: ...


class OpenAIChat:
    """OpenAI chat completions with deterministic (temperature 0) output."""

    def __init__(self, model: str, client: OpenAI | None = None) -> None:
        self._model = model
        self._client = client or OpenAI()

    def complete(self, system: str, user: str) -> LLMResponse:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        usage = response.usage
        return LLMResponse(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )
