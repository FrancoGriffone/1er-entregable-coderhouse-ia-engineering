"""Modelos de datos validados con Pydantic.

Definen la forma de los datos que entran al cliente de LLM, para que un valor
inválido falle aquí, con un mensaje claro, y no dentro de la llamada a la API.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Roles que entienden las APIs de chat. Cualquier otro valor es un error.
Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Un mensaje de la conversación, independiente del proveedor."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Role
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Parámetros de generación, comunes a todos los proveedores."""

    model_config = ConfigDict(extra="forbid")

    # None = no se envía y cada modelo usa su valor por defecto. Los modelos nuevos
    # de OpenAI solo aceptan su valor por defecto, y Anthropic ya no acepta temperature.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)


class LLMResponse(BaseModel):
    """Resultado de generate(): el texto de la respuesta o un error controlado."""

    content: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True si la llamada salió bien."""
        return self.error is None
