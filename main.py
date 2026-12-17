"""Script de validación: hace una pregunta en modo normal y en modo streaming.

El proveedor se elige con la variable LLM_PROVIDER del archivo .env, que se
carga y se valida en config.py.
"""

import asyncio
import sys

from llm_manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

QUESTION = "¿Qué es la entropía?"


async def main() -> None:
    try:
        # Carga el .env, lo valida y crea el cliente del proveedor elegido.
        client = AsyncLLMManager.get_client()
    except ValueError as exc:
        # Error de configuración: sin proveedor no hay nada útil que hacer.
        print(f"Error de configuración: {exc}")
        sys.exit(1)

    messages = [
        ChatMessage(role="system", content="Responde en español, de forma breve y clara."),
        ChatMessage(role="user", content=QUESTION),
    ]
    # Sin temperature: cada modelo usa su valor por defecto.
    config = ModelConfig(max_tokens=1024)

    print(f"Proveedor: {type(client).__name__} | Modelo: {client.model}")
    print(f"Pregunta: {QUESTION}")

    print("\n--- Modo normal: generate() ---")
    response = await client.generate(messages, config)
    if response.ok:
        print(response.content)
    else:
        print(f"[ERROR] {response.error}")

    print("\n--- Modo streaming: stream() ---")
    async for chunk in client.stream(messages, config):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
