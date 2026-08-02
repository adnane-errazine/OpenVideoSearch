

# OpenVideoSearch

> Indexa tu biblioteca de videos. Haz cualquier pregunta sobre tus grabaciones y obtén respuestas fundamentadas con citas de marcas de tiempo exactas.

<p align="center">
  <a href="https://www.openvideosearch.com/"><img alt="Website" src="https://img.shields.io/badge/website-openvideosearch.com-0ea5e9?style=for-the-badge&labelColor=0d1117" /></a>
  <a href="https://github.com/adnane-errazine/OpenVideoSearch/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/adnane-errazine/OpenVideoSearch/ci.yml?branch=main&style=for-the-badge&labelColor=0d1117&label=CI" /></a>
  <a href="https://github.com/adnane-errazine/OpenVideoSearch/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/adnane-errazine/OpenVideoSearch?style=for-the-badge&labelColor=0d1117&color=ffd700&logo=github&logoColor=white" /></a>
  <a href="https://github.com/adnane-errazine/OpenVideoSearch/releases"><img alt="Version" src="https://img.shields.io/badge/version-v0.1.0-8b5cf6?style=for-the-badge&labelColor=0d1117" /></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22c55e?style=for-the-badge&labelColor=0d1117" /></a>
</p>

---

## Demo

<p align="center">
  <img src="docs/ovs_demo.gif" alt="OpenVideoSearch demo - drop in a video, ask a question no transcript could answer, jump to the cited moment" width="800" />
</p>

Arrastra cualquier grabación, haz una pregunta que requiera comprensión (no solo coincidencia de palabras clave) y haz clic en la cita para saltar al segundo exacto. Recorrido completo en [openvideosearch.com](https://www.openvideosearch.com/#demo).

---

## ¿Qué hace?

La mayoría de las herramientas de video buscan en transcripciones. OpenVideoSearch construye una comprensión profunda de tus medios antes de que se haga una sola pregunta.

Durante la ingestión, un VLM lee cada segmento y un resumidor jerárquico produce un **VideoSummary** navegable que escala a grabaciones de más de 10 horas. Todos los segmentos se indexan para búsqueda semántica híbrida + BM25. Cuando haces una pregunta, un ciclo agéntico razona a través de todo tu corpus de medios, recupera información selectivamente, verifica con cuadros brutos y cita marcas de tiempo exactas.

El resultado: respuestas que requieren razonamiento entre múltiples medios y evidencia visual en toda una biblioteca de grabaciones.

Tipos de medios compatibles: **video** (transcripción + línea de tiempo visual), **audio** (solo transcripción), **imagen** (descripción VLM + OCR).

| | |
|---|---|
| **Entrada** | Videos, grabaciones de audio e imágenes - búsqueda en corpus a través de todo lo indexado |
| **Despliegue** | Autoalojado (este repo, MIT) o alojado con acceso anticipado (gestionado, próximamente) |
| **Modelos** | Cualquier endpoint compatible con OpenAI, en la nube o local |
| **Stack** | Python 3.12, FastAPI, React + Vite, PostgreSQL, Redis, Milvus, MinIO, arq |
| **Licencia** | MIT |

---

## Inicio rápido

### Opción 1: Modelos en la nube

Utiliza OpenAI o cualquier API compatible con OpenAI para ASR, VLM, embeddings y el agente.

**Prerrequisitos:** Docker, una clave API.

```bash
git clone https://github.com/adnane-errazine/OpenVideoSearch
cd OpenVideoSearch
cp .env.example .env
# Set the *_API_KEY values in the MODELS section (every endpoint is
# OpenAI-compatible - point the BASE_URLs anywhere)
docker compose up
```

Si tienes una GPU NVIDIA, añade la superposición de GPU para que el trabajador use NVENC para la transcodificación:

```bash
docker compose -f compose.yml -f compose.gpu.yml up
```

Abre [http://localhost:8000](http://localhost:8000).

### Opción 2: Modelos locales (requiere GPU)

Ejecuta todo el stack sin APIs externas: Qwen3.5-9B para VLM/agente, Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B vía vLLM y faster-whisper large-v3 para ASR.

```bash
git clone https://github.com/adnane-errazine/OpenVideoSearch
cd OpenVideoSearch
cp .env.example .env
# Edit .env with the local model settings from docs/local-models.md.
# The app runs in containers, so point every model BASE_URL at
# http://host.docker.internal:<port>/v1 (not localhost); the compose file
# already maps host.docker.internal to the host.
docker compose -f compose.models.yml up    # 1. local model servers (published on localhost:8100-8104)
docker compose up                          # 2. the app, in another terminal
```

Si tienes una GPU NVIDIA, ejecuta la app con la superposición de GPU en su lugar (transcodificación NVENC):

```bash
docker compose -f compose.yml -f compose.gpu.yml up
```

Consulta [docs/local-models.md](docs/local-models.md) para los requisitos de GPU, inicio por servicio y configuración completa de `.env`.

---

## Configuración

Todas las variables viven en `.env` - consulta [.env.example](.env.example) para la lista completa anotada, incluidos los endpoints de modelos y ajuste de pipelines (longitud de segmentos, ventanas de resumen, profundidad de búsqueda).

**Lo que debe soportar cada rol de modelo.** ¿Traes tus propios endpoints? Los requisitos de capacidad varían según el rol - acierta en estos y cualquier modelo compatible funcionará:

| Rol | API | Debe soportar | Ten cuidado con |
|---|---|---|---|
| **Agente (chat)** | chat completions | **visión** + **llamadas a herramientas/funciones** + una **ventana de contexto grande** | El rol más demandante: ve los cuadros como imágenes e impulsa cada recuperación como una llamada a herramienta. Un modelo solo de texto o sin herramientas **no funcionará**. vLLM local: `--max-model-len` debe coincidir con `AGENT_CONTEXT_WINDOW_TOKENS`. Los modelos de razonamiento son compatibles (establece `AGENT_REASONING_EFFORT`; local necesita `--reasoning-parser`). |
| **VLM de Ingestión** | chat completions | **visión** | Subtitula cuadros + escribe resúmenes; no necesita llamadas a herramientas. En un modelo de **razonamiento**, `VLM_INGESTION_MAX_OUTPUT_TOKENS` (predeterminado 8192) debe dejar espacio para el pensamiento *encima* de la salida visible, o los resúmenes volverán vacíos. |
| **ASR** | `/audio/transcriptions` | **marcas de tiempo a nivel de palabra** (`verbose_json` con un array `words[]`) | No negociable: las citas dependen de los tiempos de las palabras y la etapa **falla de forma evidente** sin ellas. `whisper-1` y el servicio local faster-whisper las devuelven; `gpt-4o-transcribe` **no**. No se requiere diarización de hablantes. |
| **Embeddings** | `/embeddings` | una dimensión de salida fija | `EMBED_DIM` debe ser igual a la dimensión del modelo **y** de la colección de Milvus; cambiarlo requiere una reindexación. |
| **Reranker** | Cohere `/rerank` | puntuación de relevancia | **Opcional** - déjalo vacío para desactivar; la búsqueda sigue funcionando con dense + BM25. |

Cada modelo es un triple independiente `BASE_URL` / `API_KEY` / `MODEL` - los nombres de configuración siguen protocolos, nunca proveedores, por lo que no hay cambios de proveedor ni alternativas.

---

## Cómo funciona

### Ingestión (una vez por elemento de medio)

Diferentes pipelines se ejecutan dependiendo del tipo de medio:

| Etapa | Video | Audio | Imagen |
|---|---|---|---|
| Transcodificación | ✓ ffmpeg → H.264/AAC MP4, faststart, keyframes densos | - | - |
| ASR | ✓ transcripción a nivel de palabra | ✓ igual | - |
| Cuadros | ✓ cambio de escena + cuadros de cobertura | - | ✓ la imagen es su propio cuadro |
| Segmentación + Enriquecimiento | ✓ subtítulos VLM que solapan segmentos | ✓ solo transcripción (sin VLM) | ✓ una llamada VLM (descripción + OCR) |
| Embedding | ✓ `transcript + summary` → Milvus | ✓ igual | ✓ texto del subtítulo |
| Resumen | ✓ ventanas jerárquicas de hojas + global | ✓ igual | ✓ el subtítulo es el resumen |

### Consulta (por pregunta)

Un agente de dos niveles responde cada pregunta: un **orquestador** planifica y escribe la respuesta fundamentada y citada; un subagente **buscador** hace la recuperación intensiva (búsqueda híbrida, exploraciones de términos exactos, lecturas de transcripciones, decodificación de cuadros bajo demanda) y devuelve evidencia destilada y con marca de tiempo. Para preguntas enfocadas, el orquestador recupera directamente; para las amplias, delega. Hace bucle hasta que la respuesta esté fundamentada y citada.

El contexto se gestiona automáticamente: cada llamada obtiene todo el espacio restante en la ventana del modelo (menos una reserva que garantiza espacio para la respuesta), los activos recuperados se cargan bajo demanda y se descargan cuando terminan, y los turnos anteriores se resumen, por lo que las sesiones largas, de varias horas y múltiples preguntas no desbordan. Con un modelo de razonamiento, la cadena de pensamiento se captura y muestra en un panel de pensamiento colapsable.

---

## Estructura del proyecto

```
OpenVideoSearch/
├── packages/core/              Data models, backend ABCs, config (no GPU deps)
├── apps/api/api/               FastAPI server: routers, agent loop, pipeline stages
├── apps/web/                   Vite + React SPA (served by FastAPI at / when built)
├── inference/
│   └── asr-faster-whisper/     Custom ASR inference service (faster-whisper large-v3)
├── compose.yml                 Production deployment (standalone)
├── compose.dev.yml             Local development (hot-reload + debug tools)
├── compose.gpu.yml             GPU overlay for the worker (NVENC; layer onto compose.yml)
├── compose.models.yml          Optional local inference services (standalone)
└── .env.example                All variables documented
```

---

## Infraestructura

**Producción** (`docker compose up`, o añade `-f compose.gpu.yml` con una GPU NVIDIA):

| Servicio | Puerto | |
|---|---|---|
| Interfaz Web + API | 8000 | [http://localhost:8000](http://localhost:8000) |
| Interfaz MinIO | 9001 | [http://localhost:9001](http://localhost:9001) |
| Phoenix (trazas) | 6006 | [http://localhost:6006](http://localhost:6006) |

Desarrollo (`docker compose -f compose.dev.yml up`) añade hot-reload, el servidor de desarrollo de Vite en `:3000`, y GUIs de base de datos (Attu, RedisInsight) - consulta [compose.dev.yml](compose.dev.yml).

---

## Hoja de ruta

Lo que viene a continuación:

- **Embedder de visión** Reemplazar la subtitulación VLM por segmento con un codificador de visión estilo CLIP - embeddings directos de cuadros a una fracción del costo. Habilita búsqueda basada en apariencia (encontrar cada momento que aparece un producto, logotipo o tipo de escena) sin inferencia LLM por cuadro.
- **Resolución de identidad entre videos** Reconocer y rastrear a una persona a través de toda una biblioteca de videos. Asociar hablantes y caras automáticamente, construyendo un grafo de identidad persistente.
- **Memoria entre sesiones** Memoria multironda que persiste a través de hilos, para que el agente se base en preguntas y hallazgos anteriores en lugar de comenzar desde cero en cada sesión.
- **Huella de voz** Reconocimiento de hablantes sin etiquetas de diarización, construyendo perfiles de hablantes solo a partir de audio.
- **Extracción estructurada** Extraer entidades, decisiones, tareas y líneas de tiempo de grabaciones de reuniones e entrevistas largas hacia salidas estructuradas.

---

## Contribuir

1. Haz un fork, crea una rama de características, abre un PR contra `main`
2. Ejecuta las comprobaciones en [CONTRIBUTING.md](CONTRIBUTING.md) antes de hacer push
3. Añade dependencias con `uv add --package openvideosearch-api <pkg>`, nunca edites `pyproject.toml` manualmente

---

## Autor

Desarrollado por [Adnane Errazine](https://adnane-errazine.github.io/).

---

## Licencia

[MIT](LICENSE)
