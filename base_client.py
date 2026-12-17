"""Contrato común que deben cumplir todos los clientes de LLM."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from pydantic import SecretStr

from schemas import ChatMessage, LLMResponse, ModelConfig


class BaseLLMClient(ABC):
    """Interfaz común para cualquier proveedor de LLM.

    El resto del programa solo conoce estos dos métodos, así que puede trabajar
    con cualquier proveedor sin saber cuál es.
    """

    # Resiliencia compartida por todos los clientes. Los SDKs reintentan solos
    # (con espera creciente entre intentos) los errores de red, los 429 de rate
    # limit y los errores 5xx del servidor; aquí se fija cuántas veces y cuánto
    # se espera como máximo cada solicitud.
    MAX_RETRIES = 3
    TIMEOUT_SECONDS = 60.0

    def __init__(self, model: str, api_key: SecretStr) -> None:
        self.model = model
        # La clave se guarda como SecretStr: cada cliente lee su valor real
        # (con get_secret_value) solo en el momento de crear el SDK.
        self._api_key = api_key

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> LLMResponse:
        """Devuelve la respuesta completa del modelo.

        No lanza errores de la API: si algo falla, devuelve un LLMResponse con
        el campo error completo y el programa sigue funcionando.
        """

    @abstractmethod
    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Devuelve los fragmentos de texto a medida que llegan de la API.

        No lanza errores de la API: si algo falla, el último fragmento es un
        mensaje de error controlado, armado con stream_error().
        """
        raise NotImplementedError
        yield  # Este yield convierte el método en un generador asíncrono.

    @staticmethod
    def stream_error(message: str) -> str:
        """Formato del fragmento de error que entrega stream() cuando algo falla."""
        return f"\n[ERROR] {message}"
