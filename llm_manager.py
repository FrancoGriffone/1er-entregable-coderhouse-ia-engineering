"""Elige qué cliente de LLM crear según la configuración."""

from anthropic_client import AnthropicClient
from base_client import BaseLLMClient
from config import Settings, load_settings
from openai_client import OpenAIClient


class AsyncLLMManager:
    """Lee LLM_PROVIDER y devuelve el cliente que corresponde, ya configurado."""

    # Registro de proveedores: qué clase de cliente corresponde a cada valor de LLM_PROVIDER.
    PROVIDERS: dict[str, type[BaseLLMClient]] = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
    }

    @classmethod
    def get_client(cls, settings: Settings | None = None) -> BaseLLMClient:
        """Crea el cliente del proveedor configurado.

        Si no se pasa una configuración, se lee del .env (las variables del
        sistema tienen prioridad). Lanza ValueError si falta algo o es inválido.
        """
        if settings is None:
            settings = load_settings()
        model, api_key = settings.selected_provider()
        client_class = cls.PROVIDERS[settings.llm_provider]
        return client_class(model=model, api_key=api_key)
