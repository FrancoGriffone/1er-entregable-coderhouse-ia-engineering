# Unified Async LLM Client

Cliente asíncrono unificado para **OpenAI** y **Anthropic** en Python. Ofrece una misma interfaz para los dos proveedores, con respuesta completa y en streaming, validación de datos con Pydantic y manejo de errores que no corta el programa.

El resto del código nunca sabe qué proveedor está usando: para cambiarlo se edita una línea del `.env`.

## Estructura

| Archivo | Qué hace |
|---|---|
| `config.py` | `Settings` (pydantic-settings): lee y valida el `.env`, con las API keys como `SecretStr` |
| `schemas.py` | Modelos Pydantic: `ChatMessage`, `ModelConfig` y `LLMResponse` |
| `base_client.py` | Clase abstracta `BaseLLMClient`: el contrato `generate()` / `stream()` |
| `openai_client.py` | `OpenAIClient`, basado en `AsyncOpenAI` |
| `anthropic_client.py` | `AnthropicClient`, basado en `AsyncAnthropic` |
| `llm_manager.py` | `AsyncLLMManager`: elige el cliente según `LLM_PROVIDER` |
| `main.py` | Script de validación: una pregunta en modo normal y en streaming |
| `demo_errores.py` | Simula una API key inválida, una caída de red y un rate limit |
| `.env.example` | Plantilla de las variables de entorno |
| `requirements.txt` | Dependencias con sus versiones |

## Requisitos

- Python 3.12 (probado con 3.12.10).
- Una API key del proveedor que vayas a usar (OpenAI, Anthropic o ambos).

## Instalación

El entorno virtual se crea con Python 3.12 indicando la versión explícitamente, así funciona aunque tengas otras versiones instaladas.

En Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En macOS o Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuración

Copia la plantilla y completa tus valores:

```powershell
Copy-Item .env.example .env   # en macOS/Linux: cp .env.example .env
```

| Variable | Obligatoria | Descripción |
|---|---|---|
| `LLM_PROVIDER` | Sí | `openai` o `anthropic` (no distingue mayúsculas) |
| `OPENAI_API_KEY` | Si usas OpenAI | API key de OpenAI |
| `OPENAI_MODEL` | Si usas OpenAI | Modelo de OpenAI, por ejemplo `gpt-6-luna` |
| `ANTHROPIC_API_KEY` | Si usas Anthropic | API key de Anthropic |
| `ANTHROPIC_MODEL` | Si usas Anthropic | Modelo de Anthropic, por ejemplo `claude-haiku-5-5` |

`config.py` lee el `.env` que está junto al código, así que funciona aunque ejecutes los scripts desde otra carpeta. Si una variable también está definida en el sistema, ese valor tiene prioridad sobre el del `.env`.

**Seguridad de las API keys:**

- El archivo `.env` está en `.gitignore`, así que nunca se sube al repositorio.
- Dentro del programa, las claves se guardan como `SecretStr`: si se imprimen o aparecen en un mensaje de error, se muestran como `**********`.
- El valor real se lee una sola vez, con `get_secret_value()`, al crear el cliente del SDK.

## Uso

```powershell
python main.py
```

El script pide el cliente a `AsyncLLMManager`, que carga y valida el `.env` a través de `config.py`, y pregunta "¿Qué es la entropía?" dos veces: primero con `generate()` (respuesta completa) y después con `stream()` (el texto aparece a medida que llega).

```text
Proveedor: OpenAIClient | Modelo: gpt-6-luna
Pregunta: ¿Qué es la entropía?

--- Modo normal: generate() ---
La entropía es una medida del desorden o la aleatoriedad en un sistema...

--- Modo streaming: stream() ---
La entropía es una medida del desorden o la aleatoriedad en un sistema...
```

Para usar el otro proveedor, cambia `LLM_PROVIDER=anthropic` en el `.env`. No hace falta tocar el código.

### Demo de manejo de errores

```powershell
python demo_errores.py
```

Prueba con los dos proveedores tres fallos simulados: una API key inválida, un servidor al que no se puede conectar y un servidor falso que responde siempre 429 (rate limit). No gasta tokens ni necesita claves reales. Tarda alrededor de un minuto, porque el SDK reintenta antes de rendirse. Al final confirma que el programa llegó hasta el final sin cortarse.

## Cómo funciona

### Abstracción de proveedores

- **`BaseLLMClient`** es una clase abstracta (`ABC`) con dos métodos obligatorios: `async def generate()` y `async def stream()`. No se puede instanciar, y un cliente que no implemente alguno de los dos falla al crearse.
- **`OpenAIClient`** y **`AnthropicClient`** heredan de ella. Cada uno traduce el formato común al de su SDK, y la respuesta de vuelta. Todas las diferencias entre proveedores quedan dentro de estas dos clases.
- **`AsyncLLMManager.get_client()`** carga la configuración validada (`Settings`), busca en su registro (`PROVIDERS`) la clase que corresponde a `LLM_PROVIDER` y la crea con el modelo y la API key de ese proveedor. También acepta un `Settings` ya armado, lo que sirve para hacer pruebas.

### Streaming asíncrono

`stream()` es un **generador asíncrono**: un `async def` con `yield` adentro. Se recorre con `async for` (no con `await`) y entrega cada fragmento de texto apenas llega de la API:

- **OpenAI:** se llama a `chat.completions.create(..., stream=True)` y se recorren los fragmentos, salteando los que no traen texto.
- **Anthropic:** se usa el helper `messages.stream()` dentro de un `async with`, y se recorre su `text_stream`.

Se usan solo los clientes asíncronos de cada SDK (`AsyncOpenAI` y `AsyncAnthropic`), para no bloquear el event loop mientras el modelo responde.

### Validación con Pydantic

| Modelo | Reglas |
|---|---|
| `Settings` (`config.py`) | `LLM_PROVIDER` solo puede ser `openai` o `anthropic` (acepta mayúsculas y espacios); el proveedor elegido necesita su modelo y su API key; las claves son `SecretStr` |
| `ChatMessage` | `role` solo puede ser `system`, `user` o `assistant`; `content` no puede estar vacío (se quitan los espacios de los extremos antes de validar) |
| `ModelConfig` | `temperature` entre 0 y 2, opcional (si no se indica, no se envía y cada modelo usa su valor por defecto); `max_tokens` mayor que 0 (por defecto 1024) |
| `LLMResponse` | Resultado de `generate()`: `content` con el texto, o `error` con un mensaje controlado; la propiedad `ok` dice cuál de los dos es |

`ChatMessage` y `ModelConfig` usan `extra="forbid"`, así que un campo mal escrito (por ejemplo `temperatur=1.5`) da error en lugar de ignorarse en silencio.

### Manejo de errores

Hay dos niveles:

1. **Reintentos automáticos.** Cada SDK reintenta solo, con espera creciente entre intentos, los errores de red, los 429 (rate limit) y los errores 5xx del servidor. `BaseLLMClient` fija 3 reintentos (`MAX_RETRIES`) y un tiempo máximo de 60 segundos por solicitud (`TIMEOUT_SECONDS`).
2. **Errores controlados.** Si después de reintentar el error sigue, el cliente lo atrapa y lo convierte en un mensaje claro:
   - `generate()` devuelve un `LLMResponse` con `ok=False` y el mensaje en `error`.
   - `stream()` entrega como último fragmento un mensaje que empieza con `[ERROR]`. Esto vale también si el error llega a mitad del streaming.

| Error del SDK | Mensaje controlado |
|---|---|
| `AuthenticationError` (401) | La API key fue rechazada: revisar el `.env` |
| `RateLimitError` (429) | Se alcanzó el límite de solicitudes o de cuota |
| `APITimeoutError` | La API tardó demasiado en responder |
| `APIConnectionError` | No se pudo conectar: revisar la conexión a internet |
| Otro `APIStatusError` | El código de error y el mensaje de la API |

Los errores de **configuración** (proveedor desconocido, variable faltante) son distintos: sin configuración no hay nada útil que hacer. `config.py` los reúne en un mensaje que dice qué variable revisar, y `main.py` lo muestra y termina con código de salida 1.

## Diferencias entre proveedores

Estas diferencias se resuelven dentro de cada cliente, sin que el resto del programa se entere:

| | OpenAI | Anthropic |
|---|---|---|
| Mensaje `system` | Va dentro de la lista de mensajes | Va en el parámetro aparte `system` |
| Límite de tokens | `max_completion_tokens` (el antiguo `max_tokens` está marcado como obsoleto) | `max_tokens`, obligatorio |
| `temperature` | Se envía solo si se indica: los modelos nuevos (GPT-5 en adelante) solo aceptan su valor por defecto | **No se envía nunca**: la API actual de Anthropic no acepta parámetros de muestreo y respondería con error |
| Respuesta | `choices[0].message.content` | Lista de bloques: se unen solo los de tipo `text` (el modelo puede devolver también bloques de razonamiento) |

## Agregar un proveedor nuevo

1. Crear una clase que herede de `BaseLLMClient` e implemente `generate()` y `stream()`.
2. En `config.py`: sumar el nombre al `Literal` de `llm_provider`, agregar los campos de su modelo y su API key, y devolverlos en `selected_provider()`.
3. Agregar una línea al diccionario `AsyncLLMManager.PROVIDERS`.
4. Sumar sus variables al `.env.example`.
