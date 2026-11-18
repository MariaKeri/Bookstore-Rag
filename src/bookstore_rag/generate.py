from typing import Iterator, Protocol

import ollama

from .errors import OllamaUnavailable, translate

__all__ = ["LLM", "OllamaLLM", "OllamaUnavailable", "stream"]


class LLM(Protocol):
    def stream(self, messages: list[dict]) -> Iterator[str]: ...


def stream(messages: list[dict], host: str, model: str) -> Iterator[str]:
    """Stream the model's reply piece by piece; Ollama problems become OllamaUnavailable."""
    try:
        client = ollama.Client(host=host)
        for part in client.chat(model=model, messages=messages, stream=True):
            piece = part["message"]["content"]
            if piece:
                yield piece
    except Exception as exc:
        err = translate(exc, model)
        if err:
            raise err from exc
        raise


class OllamaLLM:
    def __init__(self, host: str, model: str):
        self.host, self.model = host, model

    def stream(self, messages: list[dict]) -> Iterator[str]:
        return stream(messages, self.host, self.model)
