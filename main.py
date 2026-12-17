"""Prueba el cliente con una pregunta en modo normal y en streaming."""

import asyncio
import sys

from llm_manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

QUESTION = "¿Qué es la entropía?"


async def main() -> None:
    try:
        # Carga el .env y crea el cliente del proveedor elegido.
        client = AsyncLLMManager.get_client()
    except ValueError as exc:
        print(f"Error de configuración: {exc}")
        sys.exit(1)

    messages = [
        ChatMessage(role="system", content="Responde en español, de forma breve y clara."),
        ChatMessage(role="user", content=QUESTION),
    ]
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
