import httpx
import ollama


class OllamaUnavailable(Exception):
    """Ollama is not running or the requested model is not pulled."""


def translate(exc: Exception, model: str) -> OllamaUnavailable | None:
    """Map low-level Ollama/network errors to a user-readable exception."""
    if isinstance(exc, ollama.ResponseError):
        if exc.status_code == 404:
            return OllamaUnavailable(
                f"Model '{model}' nie je stiahnutý: spusti `ollama pull {model}`"
            )
        return OllamaUnavailable(f"Chyba Ollamy: {exc}")
    if isinstance(exc, (ConnectionError, httpx.TransportError)):
        return OllamaUnavailable("Ollama nebeží: spusti `ollama serve` (alebo appku Ollama)")
    return None
