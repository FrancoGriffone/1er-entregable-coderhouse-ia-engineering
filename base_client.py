"""Contrato común de todos los clientes de LLM."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from pydantic import SecretStr

from schemas import ChatMessage, LLMResponse, ModelConfig


class BaseLLMClient(ABC):
    """Interfaz que implementa cada proveedor."""

    # Reintentos automáticos del SDK (red, 429, 5xx) y tiempo máximo por solicitud.
    MAX_RETRIES = 3
    TIMEOUT_SECONDS = 60.0

    def __init__(self, model: str, api_key: SecretStr) -> None:
        self.model = model
        self._api_key = api_key

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> LLMResponse:
        """Devuelve la respuesta completa. Si falla, el error viene en LLMResponse."""

    @abstractmethod
    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Devuelve el texto de a fragmentos. Si falla, el último fragmento es el error."""
        raise NotImplementedError
        yield  # Convierte el método en un generador asíncrono.

    @staticmethod
    def stream_error(message: str) -> str:
        """Formato del fragmento de error de stream()."""
        return f"\n[ERROR] {message}"
