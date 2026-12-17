"""Cliente de Anthropic que cumple el contrato de BaseLLMClient."""

from collections.abc import AsyncIterator

import anthropic
from anthropic import AsyncAnthropic
from pydantic import SecretStr

from base_client import BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig


class AnthropicClient(BaseLLMClient):
    """Traduce el formato común a la API de mensajes de Anthropic, y su respuesta de vuelta."""

    def __init__(self, model: str, api_key: SecretStr) -> None:
        super().__init__(model, api_key)
        self._client = AsyncAnthropic(
            api_key=self._api_key.get_secret_value(),
            max_retries=self.MAX_RETRIES,
            timeout=self.TIMEOUT_SECONDS,
        )

    def _build_request(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        """Arma los parámetros que espera Anthropic a partir de nuestros modelos."""
        # En Anthropic las instrucciones de sistema van en un parámetro aparte,
        # no dentro de la lista de mensajes como en OpenAI.
        system_parts = [m.content for m in messages if m.role == "system"]
        conversation = [m.model_dump() for m in messages if m.role != "system"]

        request = {
            "model": self.model,
            "messages": conversation,
            # En Anthropic, max_tokens es obligatorio.
            "max_tokens": config.max_tokens,
        }
        if system_parts:
            request["system"] = "\n\n".join(system_parts)
        # config.temperature no se envía aunque se haya pedido: la API actual de
        # Anthropic ya no acepta parámetros de muestreo (temperature, top_p, top_k)
        # y respondería con error.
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
        # La respuesta es una lista de bloques (texto, razonamiento...): se unen solo los de texto.
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(content=text)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            async with self._client.messages.stream(
                **self._build_request(messages, config)
            ) as response:
                # text_stream entrega solo los fragmentos de texto, ya filtrados.
                async for text in response.text_stream:
                    yield text
        except anthropic.APIError as exc:
            # El error puede llegar antes del primer fragmento o a mitad de camino.
            yield self.stream_error(self._describe_error(exc))

    @staticmethod
    def _describe_error(exc: anthropic.APIError) -> str:
        """Convierte una excepción del SDK en un mensaje claro para el usuario.

        Se revisa de lo más específico a lo más general: varias de estas clases
        heredan de otras (por ejemplo, APITimeoutError es un APIConnectionError).
        """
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
