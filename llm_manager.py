"""Gestor que crea el cliente según LLM_PROVIDER."""

from anthropic_client import AnthropicClient
from base_client import BaseLLMClient
from config import Settings, load_settings
from openai_client import OpenAIClient


class AsyncLLMManager:
    """Devuelve el cliente del proveedor configurado."""

    # Valor de LLM_PROVIDER -> clase de cliente.
    PROVIDERS: dict[str, type[BaseLLMClient]] = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
    }

    @classmethod
    def get_client(cls, settings: Settings | None = None) -> BaseLLMClient:
        """Crea el cliente. Sin settings, lee el .env; lanza ValueError si falta algo."""
        if settings is None:
            settings = load_settings()
        model, api_key = settings.selected_provider()
        client_class = cls.PROVIDERS[settings.llm_provider]
        return client_class(model=model, api_key=api_key)
