"""Modelos Pydantic de entrada y salida del cliente."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    # Rechaza campos desconocidos y quita los espacios de los extremos.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Role
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Parámetros de generación."""

    model_config = ConfigDict(extra="forbid")

    # None = no se envía y el modelo usa su valor por defecto.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)


class LLMResponse(BaseModel):
    """Resultado de generate(): el texto o un mensaje de error."""

    content: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None
