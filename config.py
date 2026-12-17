"""Configuración leída del .env y validada con pydantic-settings."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Busca el .env junto a este archivo, no en la carpeta desde donde se ejecuta.
ENV_FILE = Path(__file__).parent / ".env"


class Settings(BaseSettings):
    """Variables de entorno. Las del sistema tienen prioridad sobre el .env."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    llm_provider: Literal["openai", "anthropic"]

    # SecretStr oculta el valor al imprimirlo (**********).
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: object) -> object:
        """Acepta mayúsculas y espacios: " OpenAI " -> "openai"."""
        return value.strip().lower() if isinstance(value, str) else value

    def selected_provider(self) -> tuple[str | None, SecretStr | None]:
        """Modelo y API key del proveedor elegido."""
        if self.llm_provider == "openai":
            return self.openai_model, self.openai_api_key
        return self.anthropic_model, self.anthropic_api_key

    @model_validator(mode="after")
    def check_selected_provider(self) -> "Settings":
        """Exige modelo y API key solo al proveedor elegido."""
        model, api_key = self.selected_provider()
        prefix = self.llm_provider.upper()
        missing = [
            name
            for name, value in ((f"{prefix}_MODEL", model), (f"{prefix}_API_KEY", api_key))
            if not value
        ]
        if missing:
            raise ValueError(f"para usar {self.llm_provider} falta definir {', '.join(missing)}")
        return self


def load_settings() -> Settings:
    """Lee la configuración. Si falla, lanza ValueError con la variable a revisar."""
    try:
        return Settings()
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            field = ".".join(str(part) for part in error["loc"]).upper()
            message = error["msg"].removeprefix("Value error, ")
            problems.append(f"{field}: {message}" if field else message)
        raise ValueError("Revisa el archivo .env: " + "; ".join(problems)) from exc
