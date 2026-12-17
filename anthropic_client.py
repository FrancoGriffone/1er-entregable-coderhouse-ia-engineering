"""Cliente de Anthropic."""

from collections.abc import AsyncIterator

import anthropic
from anthropic import AsyncAnthropic
from pydantic import SecretStr

from base_client import BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig


class AnthropicClient(BaseLLMClient):
    """Implementa BaseLLMClient con AsyncAnthropic."""

    def __init__(self, model: str, api_key: SecretStr) -> None:
        super().__init__(model, api_key)
        self._client = AsyncAnthropic(
            api_key=self._api_key.get_secret_value(),
            max_retries=self.MAX_RETRIES,
            timeout=self.TIMEOUT_SECONDS,
        )

    def _build_request(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        """Traduce nuestros modelos al formato de Anthropic."""
        # El mensaje system va en un parámetro aparte, no en la lista.
        system_parts = [m.content for m in messages if m.role == "system"]
        conversation = [m.model_dump() for m in messages if m.role != "system"]

        request = {
            "model": self.model,
            "messages": conversation,
            "max_tokens": config.max_tokens,  # Obligatorio en Anthropic.
        }
        if system_parts:
            request["system"] = "\n\n".join(system_parts)
        # temperature no se envía: la API actual de Anthropic no la acepta.
        return request

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> LLMResponse:
        try:
            response = await self._client.messages.create(
                **self._build_request(messages, config)
            )
        except anthropic.APIError as exc:
            return LLMResponse(error=self._describe_error(exc))
        # Se unen solo los bloques de texto (puede haber bloques de razonamiento).
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(content=text)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            async with self._client.messages.stream(
                **self._build_request(messages, config)
            ) as response:
                async for text in response.text_stream:
                    yield text
        except anthropic.APIError as exc:
            yield self.stream_error(self._describe_error(exc))

    @staticmethod
    def _describe_error(exc: anthropic.APIError) -> str:
        """Traduce el error del SDK a un mensaje claro (de lo más específico a lo más general)."""
        if isinstance(exc, anthropic.AuthenticationError):
            return "Anthropic rechazó la API key. Revisa ANTHROPIC_API_KEY en el archivo .env."
        if isinstance(exc, anthropic.RateLimitError):
            return (
                "Anthropic: se alcanzó el límite de solicitudes (rate limit), "
                "incluso después de reintentar. Espera un momento y vuelve a intentarlo."
            )
        if isinstance(exc, anthropic.APITimeoutError):
            return "Anthropic tardó demasiado en responder (timeout), incluso después de reintentar."
        if isinstance(exc, anthropic.APIConnectionError):
            return "No se pudo conectar con Anthropic. Revisa tu conexión a internet."
        if isinstance(exc, anthropic.APIStatusError):
            return f"Anthropic respondió con un error {exc.status_code}: {exc.message}"
        return f"Error inesperado de la API de Anthropic: {exc}"
