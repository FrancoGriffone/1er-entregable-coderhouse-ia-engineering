"""Simula errores de la API (key inválida, sin red, rate limit) sin gastar tokens."""

import asyncio
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llm_manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

# Variables de cada proveedor: API key, URL del servidor y modelo.
PROVIDER_ENV = {
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL"),
}
FAKE_API_KEY = "clave-falsa-para-la-demo"
DEMO_MODEL = "modelo-de-prueba"
UNREACHABLE_URL = "http://127.0.0.1:9"  # Puerto sin servidor: simula la falta de red.

MESSAGES = [ChatMessage(role="user", content="¿Qué es la entropía?")]
CONFIG = ModelConfig(max_tokens=50)


class RateLimitHandler(BaseHTTPRequestHandler):
    """Servidor falso que responde siempre 429."""

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = b'{"error": {"type": "rate_limit_error", "message": "Rate limit simulado"}}'
        self.send_response(429)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        """No muestra cada pedido en la consola."""


def start_rate_limit_server() -> str:
    """Levanta el servidor falso en segundo plano y devuelve su URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), RateLimitHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


async def run_case(title: str, env_changes: dict[str, str]) -> None:
    """Prueba generate() y stream() con otras variables de entorno, y después las restaura."""
    previous = {name: os.environ.get(name) for name in env_changes}
    os.environ.update(env_changes)
    try:
        client = AsyncLLMManager.get_client()
        print(f"\n  {title}")
        start = time.perf_counter()

        response = await client.generate(MESSAGES, CONFIG)
        print(f"    generate() -> ok={response.ok} | {response.error}")

        print("    stream()   -> ", end="")
        async for chunk in client.stream(MESSAGES, CONFIG):
            print(chunk.strip(), end="", flush=True)
        print(f"\n    (los dos pedidos tardaron {time.perf_counter() - start:.1f} s)")
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


async def main() -> None:
    rate_limit_url = start_rate_limit_server()

    for provider, (key_env, url_env, model_env) in PROVIDER_ENV.items():
        print(f"\n=== Proveedor: {provider} ===")
        base = {"LLM_PROVIDER": provider, key_env: FAKE_API_KEY, model_env: DEMO_MODEL}
        await run_case("1. API key inválida", base)
        await run_case("2. Sin conexión de red", {**base, url_env: UNREACHABLE_URL})
        await run_case("3. Rate limit (429)", {**base, url_env: rate_limit_url})

    print("\nEl programa llegó al final: ningún error lo cortó.")


if __name__ == "__main__":
    asyncio.run(main())
