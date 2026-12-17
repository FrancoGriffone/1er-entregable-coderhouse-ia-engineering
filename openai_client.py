"""Cliente de OpenAI."""

from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI
from pydantic import SecretStr

from base_client import BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig


class OpenAIClient(BaseLLMClient):
    """Implementa BaseLLMClient con AsyncOpenAI."""

    def __init__(self, model: str, api_key: SecretStr) -> None:
        super().__init__(model, api_key)
        self._client = AsyncOpenAI(
            api_key=self._api_key.get_secret_value(),
            max_retries=self.MAX_RETRIES,
            timeout=self.TIMEOUT_SECONDS,
        )

    def _build_request(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        """Traduce nuestros modelos al formato de OpenAI."""
        request = {
            "model": self.model,
            "messages": [message.model_dump() for message in messages],
            "max_completion_tokens": config.max_tokens,
        }
        # Los modelos nuevos solo aceptan la temperatura por defecto.
        if config.temperature is not None:
            request["temperature"] = config.temperature
        return request

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> LLMResponse:
        try:
            response = await self._client.chat.completions.create(
                **self._build_request(messages, config)
            )
        except openai.APIError as exc:
            return LLMResponse(error=self._describe_error(exc))
        return LLMResponse(content=response.choices[0].message.content or "")

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            response = await self._client.chat.completions.create(
                **self._build_request(messages, config), stream=True
            )
            async for chunk in response:
                # Se saltan los fragmentos sin texto.
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except openai.APIError as exc:
            yield self.stream_error(self._describe_error(exc))

    @staticmethod
    def _describe_error(exc: openai.APIError) -> str:
        """Traduce el error del SDK a un mensaje claro (de lo más específico a lo más general)."""
        if isinstance(exc, openai.AuthenticationError):
            return "OpenAI rechazó la API key. Revisa OPENAI_API_KEY en el archivo .env."
        if isinstance(exc, openai.RateLimitError):
            return (
                "OpenAI: se alcanzó el límite de solicitudes o de cuota (rate limit), "
                "incluso después de reintentar. Espera un momento y vuelve a intentarlo."
            )
        if isinstance(exc, openai.APITimeoutError):
            return "OpenAI tardó demasiado en responder (timeout), incluso después de reintentar."
        if isinstance(exc, openai.APIConnectionError):
            return "No se pudo conectar con OpenAI. Revisa tu conexión a internet."
        if isinstance(exc, openai.APIStatusError):
            return f"OpenAI respondió con un error {exc.status_code}: {exc.message}"
        return f"Error inesperado de la API de OpenAI: {exc}"
