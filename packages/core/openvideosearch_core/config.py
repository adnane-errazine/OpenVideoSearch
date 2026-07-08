# packages/core/openvideosearch_core/config.py
"""Application settings — loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Logging ──────────────────────────────────────────────────────────────
    # log_debug — enable colourful console logging (dev) instead of JSON lines (prod).
    log_debug: bool = False

    # ── Auth ──────────────────────────────────────────────────────────────────
    auth_enabled: bool = False
    jwt_secret: str = "change-me-in-production"
    # Stable UUID used as owner for all records when AUTH_ENABLED=false.
    # Override if you want a custom local identity.
    local_user_id: str = "00000000-0000-0000-0000-000000000001"
    # Default = localhost origins only, NOT "*": with a wildcard, any website a
    # self-hoster visits can read their library (and delete media) via drive-by
    # fetch() to localhost:8000. Same-origin use (the API serves the SPA at /)
    # needs no CORS at all; these defaults exist for the Vite dev server. Serving
    # the UI from another origin? Set CORS_ALLOWED_ORIGINS explicitly.
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./openvideosearch.db"

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379"

    # ── Storage (MinIO / Cloudflare R2) ───────────────────────────────────────
    storage_endpoint: str = "http://localhost:9000"
    # Browser-facing URL for presigned URLs — differs from storage_endpoint in Docker
    # where the internal hostname (minio:9000) isn't reachable by the browser.
    storage_public_endpoint: str = ""  # defaults to storage_endpoint when empty
    storage_access_key: str = "minioadmin"
    storage_secret_key: str = "minioadmin"
    storage_bucket: str = "openvideosearch"
    storage_region: str = "us-east-1"

    # Model config is class-based: every variable names a PROTOCOL (OpenAI-compatible,
    # Cohere-compatible), never a vendor. OpenAI, Cohere, vLLM, Azure, TEI, the bundled
    # sidecars … are all just instances you point a BASE_URL at.

    # ── ASR — any OpenAI-compatible /audio/transcriptions endpoint ───────────
    # The model MUST return word-level timestamps via verbose_json +
    # timestamp_granularities=["word"] (whisper-1 does; gpt-4o-transcribe does not —
    # fails loud at runtime). The bundled faster-whisper sidecar speaks the same API.
    asr_openai_compatible_base_url: str = "https://api.openai.com/v1"
    asr_openai_compatible_api_key: str = ""
    asr_openai_compatible_model: str = "whisper-1"
    # Per-call upload ceiling (bytes). Files above it are chunked on silence before
    # upload. 25 MB = OpenAI's cap. 0 = no ceiling (endpoint streams long audio itself,
    # e.g. the faster-whisper sidecar) — chunking is skipped entirely.
    asr_max_upload_bytes: int = Field(default=25_000_000, ge=0)
    # asr_chunk_size_safety — when an upload exceeds asr_max_upload_bytes it is split on
    # silence; each chunk targets this FRACTION of the byte cap. Chunk length is derived from
    # the file's measured bitrate (it's about size, not a fixed duration), so dense audio
    # yields shorter chunks. Headroom (<1.0) absorbs the silence-snap drift (±20%) + within-
    # file density variance; segment_flac still hard-errors if a chunk somehow exceeds the cap.
    asr_chunk_size_safety: float = Field(default=0.70, gt=0.0, le=0.95)
    # Max concurrent chunk transcriptions per media item.
    asr_chunk_concurrency: int = Field(default=4, ge=1, le=16)
    # language is NOT here -- it is passed per-video from the UI at upload time

    # ── VLM (ingestion) — OpenAI-compatible chat endpoint with vision ────────
    # Captions every segment at upload time (one call per segment) and builds the
    # hierarchical summary. Can be a cheaper model than the chat one.
    vlm_ingestion_openai_compatible_base_url: str = "https://api.openai.com/v1"
    vlm_ingestion_openai_compatible_api_key: str = ""
    vlm_ingestion_openai_compatible_model: str = "gpt-5.4-nano"
    # Google Vertex AI auth — provide exactly one or neither; json takes priority over file.
    # _FILE: path to a service-account JSON on disk (dev / bind-mount).
    # _JSON: raw JSON content as a string (prod / injected by a secret manager).
    # Empty = static-key auth (non-Vertex endpoints, or already using ADC).
    vlm_ingestion_openai_compatible_service_account_file: str = ""
    vlm_ingestion_openai_compatible_service_account_json: str = ""
    # vlm_ingestion_max_output_tokens — token cap on a single ingestion VLM call (segment
    # captions, image captions, chapters, and window/global summaries all use it). On a
    # reasoning model this budget is shared between thinking and visible text, so it must sit
    # well above the visible target or the model thinks, hits the cap, and returns an empty
    # (truncated) generation. 8K leaves ample thinking room above the proportional summary
    # target (which is derived separately and kept well under this). This is an output cap, NOT
    # an input budget: the prompt (frames + segment text) is bounded separately inside each stage.
    vlm_ingestion_max_output_tokens: int = Field(default=8192, ge=256, le=128_000)

    # vlm_ingestion_reasoning_effort — reasoning_effort sent on ingestion caption/summary
    #   calls. "" omits it (model default); "low" | "medium" | "high" otherwise. Captioning is
    #   descriptive, not deductive, so the lowest tier keeps token cost and latency down. Sent
    #   as a top-level kwarg (Gemini's compat endpoint maps it to a thinking budget).
    vlm_ingestion_reasoning_effort: str = ""

    # ── VLM (chat) — OpenAI-compatible chat endpoint with vision ─────────────
    # Powers the agent (orchestrator + searcher + compaction). Must accept images
    # (zoom_clip frames land in its context) and support tool calling.
    vlm_chat_openai_compatible_base_url: str = "https://api.openai.com/v1"
    vlm_chat_openai_compatible_api_key: str = ""
    vlm_chat_openai_compatible_model: str = "gpt-5.4-nano"
    # Google Vertex AI auth — same _FILE / _JSON duality as the ingestion VLM above.
    vlm_chat_openai_compatible_service_account_file: str = ""
    vlm_chat_openai_compatible_service_account_json: str = ""

    # ── Milvus ────────────────────────────────────────────────────────────────
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""  # optional: "user:password" for auth

    # ── Upload limits ─────────────────────────────────────────────────────────
    limit_max_upload_mb: int = 10_000  # 10GB
    limit_max_video_duration_sec: int = 28800  # 8 hours

    # ── Segmentation ─────────────────────────────────────────────────────────
    # Each segment is the atomic unit of VLM captioning and vector search.
    # One VLM call is made per segment, so segment count ≈ ingestion cost.
    #
    # segment_duration_sec — how many seconds each segment spans.
    #   Shorter (e.g. 30s): finer retrieval granularity, but more VLM calls.
    #   Longer (e.g. 90s): cheaper ingestion, but search hits cover a wider time range.
    #   Default 60s balances retrieval granularity, VLM cost, and chapter-boundary resolution.
    segment_duration_sec: int = Field(default=60, ge=15, le=300)

    # segment_overlap_sec — how many seconds consecutive segments share.
    #   Overlap lets a query near a segment boundary match either adjacent segment.
    #   overlap_pct = overlap / duration; 15–25% → high recall, 5–10% → cost efficiency.
    #   Must be less than segment_duration_sec (enforced by validator).
    #   At 60s/10s: ~216 segments for a 3h video vs 180 at 0s overlap (+20% cost).
    segment_overlap_sec: int = Field(default=10, ge=0, le=60)

    # ── Enrichment (VLM visual understanding per segment) ────────────────────
    # caption_max_scene_change_frames — budget for scene-change frames per segment.
    #   Scene-change frames are ranked by their visual score (higher = more distinct cut)
    #   and the top N are taken first. They capture visual transitions and key moments.
    #   Raise this if the VLM misses important visual changes; lower to cut cost.
    #   Default 15 is safe for most 60s segments (one change every ~4s).
    caption_max_scene_change_frames: int = Field(default=15, ge=0, le=30)

    # caption_max_frames — hard cap on total frames injected into one VLM call.
    #   After scene-change frames fill their budget, remaining slots are filled with
    #   uniformly-spaced coverage frames. Total = scene_taken + coverage_fill ≤ max.
    #   Higher values give the VLM more visual context but increase per-call cost.
    #   LLM vision models typically charge per image tile (e.g. 512×512 = 1 tile).
    caption_max_frames: int = Field(default=20, ge=1, le=40)

    # enrich_transcript_context_sec — how many seconds of transcript before/after the
    #   segment is included in the VLM prompt for narrative context.
    #   Raise for dense dialogue where cross-segment references matter.
    #   Lower to reduce prompt size if the VLM is confusing context with content.
    enrich_transcript_context_sec: int = Field(default=60, ge=0, le=300)

    # enrich_vlm_concurrency — max VLM caption calls in flight at once during segment
    #   enrichment (one call per segment). Without a cap, a long video fires every segment's
    #   call simultaneously; providers answer the herd with 429s whose exponential backoff
    #   serializes them the slow way. Cap it so calls drain steadily. Raise for a provider
    #   with generous rate limits; lower for a rate-limited/trial endpoint.
    enrich_vlm_concurrency: int = Field(default=4, ge=1, le=32)

    # ingest_max_concurrent_videos — how many videos the arq worker ingests in parallel (arq
    #   max_jobs). Each ingestion holds ffmpeg transcode + decoded frames in memory, so the
    #   ceiling is RAM, not CPU: too many at once OOMs a small host and (under uvicorn
    #   --workers) can crash-loop the API, whose restart marks in-flight media failed. Raise on
    #   a big server; keep low (2–3) on a memory-constrained box.
    ingest_max_concurrent_videos: int = Field(default=6, ge=1, le=16)

    # gpu_transcode_concurrency — max simultaneous GPU (NVENC) transcodes per worker process. The
    #   GPU has a single encode engine and limited VRAM, so concurrent transcodes time-slice it and
    #   add memory pressure; this is capped independently of ingest_max_concurrent_videos (which is
    #   RAM-bound). Keep at 1 on a small card shared with a resident model (e.g. local ASR); raise
    #   on a dedicated GPU. Only the GPU encode tiers count against it — CPU-only transcodes don't.
    gpu_transcode_concurrency: int = Field(default=2, ge=1, le=8)

    # ── Frame extraction ──────────────────────────────────────────────────────
    # frame_scene_threshold — minimum scene-change score [0, 1] for a frame to be
    #   classified as a scene-change frame. Uses ffmpeg's scdet filter internally.
    #   0.0 = every frame is a scene change; 1.0 = only complete frame replacements.
    #   Lower → more scene frames extracted, higher VLM input, more visual coverage.
    #   Higher → fewer but more significant cuts; misses gradual transitions.
    #   Good starting range: 0.2–0.5. Default 0.3 works well for slide presentations.
    frame_scene_threshold: float = Field(default=0.3, ge=0.0, le=1.0)

    # frame_coverage_interval_sec — seconds between consecutive coverage frames.
    #   Coverage frames fill the uniform grid on top of scene-change frames.
    #   Lower (e.g. 1s) → dense coverage, catches slow-changing content like code demos.
    #   Higher (e.g. 5s) → sparse coverage, reduces storage and manifest size.
    #   Coverage frames near a scene-change frame (within interval/2) are dropped
    #   to avoid near-duplicates. Default 2s gives ~1 frame per interval minimum.
    frame_coverage_interval_sec: float = Field(default=2.0, ge=0.5, le=10.0)

    # ── Video summary (hierarchical) ─────────────────────────────────────────
    # The summary is built in two phases:
    #   Level 1 (TIME-based): segments are grouped into fixed-duration windows.
    #     Each window → one LLM call → a leaf WindowSummary (persisted, agent-visible).
    #   Level 2+ (COUNT-based): leaf summaries are recursively merged in groups of
    #     target_fanin until only one group remains → global_summary (persisted).
    # This scales to 10+ hours: a 3h video produces ~18 leaf windows → 2 merge calls
    # → 1 global call = 21 LLM calls total.

    # video_summary_window_sec — duration in seconds of each leaf window.
    #   Each window is summarized from its segment_summaries (not raw transcript).
    #   Shorter windows (e.g. 300s = 5 min) → finer timeline navigation for the agent.
    #   Longer windows (e.g. 3600s = 1 hr) → fewer leaf windows, cheaper but coarser.
    #   Default 600s (10 min) balances navigation granularity and cost.
    video_summary_window_sec: int = Field(default=600, ge=120, le=3600)

    # video_summary_target_fanin — max items per merge LLM call at level 2+.
    #   Bounds input size at each recursive merge. With 15: each call sees at most
    #   15 × ~800 tokens = ~12K tokens of input — comfortable for any modern LLM.
    #   Lower (e.g. 5) → more calls but each is less lossy; higher (e.g. 30) → fewer
    #   calls but each compresses harder. Default 15 is the sweet spot.
    video_summary_target_fanin: int = Field(default=15, ge=5, le=40)

    # video_summary_output_ratio — target output size as a fraction of input tokens.
    #   Each LLM call is given max_tokens = input_tokens * ratio, clamped to [min, max].
    #   The prompt tells the LLM this target so it can self-pace.
    #   Lower (e.g. 0.10) → more aggressive compression; higher (e.g. 0.35) → richer.
    #   Default 0.20 means a 5K-token input window produces a ~1K-token summary.
    video_summary_output_ratio: float = Field(default=0.20, ge=0.05, le=0.50)

    # video_summary_max_output_tokens — ceiling on the VISIBLE summary target (the "~N tokens"
    #   figure the prompt states). Kept well under vlm_ingestion_max_output_tokens (the API cap)
    #   so a reasoning model always has thinking room above the target. Prevents pathological
    #   cases (e.g. 100K input accidentally targeting a 20K-token summary).
    video_summary_max_output_tokens: int = Field(default=4096, ge=1024, le=20_000)

    # video_summary_min_output_tokens — floor on the visible summary target.
    #   Ensures even tiny windows (e.g. a single segment) get a meaningful summary.
    #   Raise if summaries of short content are too terse.
    video_summary_min_output_tokens: int = Field(default=512, ge=128, le=4096)

    # ── Agent (Q&A) ───────────────────────────────────────────────────────────
    # agent_max_tool_calls — per-agent (orchestrator AND each searcher) tool-call ceiling.
    #   This is a runaway-loop SANITY guard, not a planning budget: per-call context is already
    #   bounded (zoom_clip ≤10 frames, text results ≤agent_tool_result_token_cap), so set it
    #   generously. Costs of a high ceiling are latency/$ (more sequential calls) and context
    #   accumulation (handled by compaction against the input budget), not overflow.
    # Default 25: at ~130 tok/s output and a growing re-sent context, every call past the
    # answer point is pure latency + spend — a 45-call spree on one question cost 2.6M
    # input tokens. Capable models settle questions in well under 25; raise it for long
    # sweeps rather than living with a high ceiling.
    agent_max_tool_calls: int = Field(default=25, ge=1, le=200)

    # agent_max_question_tool_calls — TOTAL tool-call ceiling across one question (orchestrator +
    #   every searcher it spawns). agent_max_tool_calls bounds a single agent; this bounds the whole
    #   question, so endless re-delegation / re-search on an unanswerable detail can't run away. At
    #   the limit each agent winds down to a final answer (no failure). Raise for long-video sweeps.
    agent_max_question_tool_calls: int = Field(default=40, ge=1, le=400)

    # agent_orchestrator_direct_tools — give the orchestrator the searcher's retrieval tools
    #   (hybrid_search, find_mentions, read_span, zoom_clip) so it can answer simple questions
    #   itself and reserve run_searcher_subagent for heavy/parallel/debris-generating work. The
    #   model chooses per question (prompt decision rule). Off = pure two-tier (orchestrator routes
    #   + delegates only). Kept as a flag so the golden eval can A/B unified vs two-tier.
    agent_orchestrator_direct_tools: bool = True

    # agent_run_max_concurrent_executions — max parallel agent runs across all users.
    agent_run_max_concurrent_executions: int = Field(default=20, ge=1)

    # ── Token limits: INPUT (prompt) and OUTPUT (generation) are independent ──────
    # The prompt can only be built in the input space; generation is capped separately.
    # Many models share one window between the two, but some (Gemini: ~1M in / 64k out)
    # cap them independently — so OVS exposes input and output as two distinct knobs and
    # never assumes window == input + output.
    #
    # agent_context_window_tokens — the model's total context window. Used as the
    #   reference the input ceiling is derived from when agent_max_input_tokens is 0.
    #   For local vLLM this MUST equal the served --max-model-len.
    agent_context_window_tokens: int = Field(default=131_072, ge=8_000)
    # agent_max_input_tokens — hard ceiling on PROMPT (input) tokens per call: the most the
    #   assembled context may occupy before mid-run compaction trims it. 0 = derive it as
    #   context_window − 2×reserve. Set explicitly for split-budget models to exploit a large
    #   input window independently of the small output cap below.
    agent_max_input_tokens: int = Field(default=0, ge=0)
    # agent_max_output_tokens — hard ceiling on a single call's OUTPUT (completion) tokens,
    #   independent of the input window. Some models pair a large input window with a smaller
    #   per-call output cap (Gemini: 1M in / 64k out); without this the window-derived
    #   max_completion can exceed that cap and the request is rejected. 0 = no explicit cap
    #   (output limited only by the remaining window room).
    agent_max_output_tokens: int = Field(default=0, ge=0)

    # agent_tool_result_token_cap — token budget for a single tool result returned
    #   to the agent. Oversized results are truncated before entering context.
    #   Raise if the agent complains that tool results are cut off.
    agent_tool_result_token_cap: int = Field(default=6_000, ge=500)

    # ── Agent completion budget (per call; see docstring below) ───────────────
    # The model only enforces input + completion ≤ window, per call. So each call gets
    #   max_completion = window − input − reserve   (give the agent all remaining room)
    #   thinking_token_budget = reasoning_budget_ratio × max_completion
    # No fixed reservation and no per-run output limit — `reserve` is the single buffer that
    # is never allocated (absorbs token-count error) AND the floor the answer can't drop below.
    # When input would push the answer below `reserve`, compaction must free room (Level 2);
    # until then the per-call input backstop is `window − 2×reserve`.
    # agent_reserve_tokens — the buffer+floor (≈20k on a 128k window).
    agent_reserve_tokens: int = Field(default=20_000, ge=2_000)
    # agent_reasoning_budget_ratio — share of each call's completion budget reasoning may use;
    #   the answer keeps the rest. Requires a reasoning model + --reasoning-parser to have effect.
    agent_reasoning_budget_ratio: float = Field(default=0.60, ge=0.0, le=0.9)

    # agent_max_user_message_tokens — user messages exceeding this are truncated
    #   before entering the agent's context to prevent runaway input.
    agent_max_user_message_tokens: int = Field(default=32_000, ge=1_000)

    # agent_image_token_estimate — tokens to budget per image injected into context.
    #   Used for budget accounting only (not billed by this estimate).
    #   Default 1536 ≈ one 512×512 tile at OpenAI's counting rate.
    agent_image_token_estimate: int = Field(default=1536, ge=64)

    # agent_tokenizer_model_name — tiktoken model name for token counting.
    #   Empty = auto-detect from the agent model name.
    agent_tokenizer_model_name: str = ""

    # Compaction (run-start and mid-run) triggers at the input ceiling (window − 2×reserve);
    # there is no separate trigger ratio — see token_budget.usable_input_budget.

    # agent_compaction_min_messages — minimum number of messages before compaction
    #   is eligible. Prevents compacting runs that are still in their early turns.
    agent_compaction_min_messages: int = Field(default=16, ge=2)

    # agent_compaction_keep_recent_messages — FLOOR on the most-recent messages kept verbatim
    #   after compaction (the "live" context the agent needs to continue). The shed is driven by
    #   a token budget (below); this is only the minimum so a turn is never fully summarized away.
    agent_compaction_keep_recent_messages: int = Field(default=8, ge=1)

    # agent_compaction_shed_to_ratio — the TARGET the shed compacts DOWN to, as a fraction of the
    #   input ceiling (the trigger = usable_input_budget = window − 2×reserve). Compaction keeps
    #   the most-recent messages whose tokens fit ratio×ceiling and summarizes the rest — a TOKEN
    #   budget, not a message count, so one oversized message can't keep the kept region near the
    #   trigger and cause re-compaction churn. Must be < 1 so the post-shed size sits below the
    #   trigger (hysteresis: trigger high, shed low → a gap before it can re-trigger). Lower =
    #   shed harder / more headroom; higher = gentler / less headroom.
    agent_compaction_shed_to_ratio: float = Field(default=0.6, gt=0.0, lt=1.0)

    # agent_inflight_compaction_enabled — mid-run compaction. When the live context crosses
    #   the input ceiling during a run, summarize prior turns (orchestrator) or strip the
    #   current round's reasoning (searcher) instead of erroring. Off → the per-call backstop
    #   error of Level 1.
    agent_inflight_compaction_enabled: bool = True

    # agent_compaction_summary_ratio — target output size of the compaction summary
    #   as a fraction of the compacted messages' token count. 0.20 = the compacted
    #   history is summarized into ~20% of its original size.
    agent_compaction_summary_ratio: float = Field(default=0.20, ge=0.05, le=0.50)

    # agent_stale_run_timeout_minutes — minutes of inactivity before a run is
    #   considered stale and cleaned up. Prevents leaking run state in Redis.
    agent_stale_run_timeout_minutes: int = Field(default=15, ge=1)

    # ── Agent reasoning (OSS reasoning models via vLLM reasoning bricks) ──────────
    # agent_reasoning_effort — reasoning_effort sent to the orchestrator & searcher.
    #   "" omits the field (no reasoning); "low" | "medium" | "high" enable thinking.
    #   Requires the vLLM server started with --reasoning-parser. Compaction never sets
    #   this and forces enable_thinking=false — summarization needs no scratchpad.
    #   The per-call thinking_token_budget is derived (reasoning_budget_ratio × max_completion);
    #   see the agent completion-budget block above.
    agent_reasoning_effort: str = ""

    # ── Observability ─────────────────────────────────────────────────────────
    phoenix_tracing_enabled: bool = False
    phoenix_collector_endpoint: str = "http://localhost:6006"
    # agent_trace_payloads_enabled — if True, full message payloads are logged to
    #   Phoenix spans. Very verbose; enable only for debugging.
    agent_trace_payloads_enabled: bool = False
    agent_trace_payload_max_chars: int = Field(default=20_000, ge=500)

    # ── Embedder — any OpenAI-compatible /embeddings endpoint ────────────────
    # Instances: OpenAI, vLLM pooling models, TEI, Cohere's compatibility API
    # (https://api.cohere.ai/compatibility/v1), …
    embed_openai_compatible_base_url: str = "https://api.openai.com/v1"
    embed_openai_compatible_api_key: str = ""
    embed_openai_compatible_model: str = "text-embedding-3-small"
    # embed_dim — output dimension expected from the embedding model.
    #   For OpenAI text-embedding-3-small: set to 1024 (truncated from 1536).
    #   For local Qwen3-Embedding-0.6B: set to the model's native dimension (e.g. 1024).
    #   Changing this after a Milvus collection is created requires wiping and reindexing.
    embed_dim: int = Field(default=1024, ge=64, le=8192)

    # ── Embedder: Google Vertex AI (native :predict — NOT OpenAI-compatible) ──
    # Set embed_google_vertex_model to use Vertex's own embedding models
    # (gemini-embedding-001 → 3072-d, text-embedding-005 → 768-d) instead of the
    # OpenAI-compatible embedder above; Vertex's OpenAI shim does not serve them.
    # Auth is the service-account file (OAuth2). embed_dim MUST match the model.
    embed_google_vertex_project: str = ""
    embed_google_vertex_location: str = "us-central1"
    embed_google_vertex_model: str = ""
    # Google Vertex AI auth — same _FILE / _JSON duality as the VLM fields above.
    embed_google_vertex_service_account_file: str = ""
    embed_google_vertex_service_account_json: str = ""

    # ── Reranker — any Cohere-compatible /rerank endpoint (optional) ─────────
    # POST {base_url}/rerank with {model, query, documents, top_n}. Instances:
    # Cohere (base_url=https://api.cohere.com/v2), vLLM (…/v1), Jina.
    # reranker_mode — what to do when a reranker is/isn't configured:
    #   auto     — use reranker when base_url is set; Milvus RRF order when not
    #   off      — always skip reranking; return Milvus RRF results
    #   required — fail loudly when no reranker is configured
    reranker_mode: str = "auto"  # auto | off | required
    reranker_cohere_compatible_base_url: str = ""
    reranker_cohere_compatible_api_key: str = ""
    reranker_cohere_compatible_model: str = ""

    # ── Search (hybrid retrieval) ──────────────────────────────────────────────
    # search_top_k_semantic — candidate pool size from dense (embedding) search.
    #   Raise for better recall on large corpora; lower to reduce Milvus load.
    search_top_k_semantic: int = Field(default=20, ge=5, le=100)

    # search_top_k_bm25 — candidate pool size from sparse (BM25 keyword) search.
    #   BM25 excels at exact term matching; semantic covers paraphrase.
    #   Both pools are merged before reranking.
    search_top_k_bm25: int = Field(default=20, ge=5, le=100)

    # The number of results returned is the agent's per-call `max_results` (default 10),
    # clamped to HYBRID_SEARCH_MAX_RESULTS (the fused candidate pool). It is independent of
    # the reranker: a reranker only reorders the pool; with no reranker the RRF-fused order is
    # returned. The old `search_top_n_rerank` knob was removed — it wrongly tied result count
    # to reranking (it capped the no-reranker path too). See video_retrieval_tools.hybrid_search.

    # ── Known placeholder values that must be changed for production ──────────
    _WEAK_JWT_SECRETS: frozenset[str] = frozenset({"change-me-in-production", ""})
    _WEAK_STORAGE_KEYS: frozenset[str] = frozenset({"minioadmin", ""})

    @model_validator(mode="after")
    def _resolve_settings(self) -> "Settings":
        if self.segment_overlap_sec >= self.segment_duration_sec:
            raise ValueError(
                f"segment_overlap_sec must be less than segment_duration_sec "
                f"(got overlap={self.segment_overlap_sec}, duration={self.segment_duration_sec})"
            )

        if self.auth_enabled:
            if self.jwt_secret in self._WEAK_JWT_SECRETS:
                raise ValueError(
                    "AUTH_ENABLED=true but JWT_SECRET is still the placeholder default. "
                    "Set a strong random secret: "
                    'python -c "import secrets; print(secrets.token_hex(32))"'
                )
            if self.cors_allowed_origins == ["*"]:
                raise ValueError(
                    "AUTH_ENABLED=true but CORS_ALLOWED_ORIGINS is still '*'. "
                    "Browsers reject credentialed requests to wildcard origins. "
                    "Set CORS_ALLOWED_ORIGINS to your frontend's actual origin(s)."
                )
            if (
                self.storage_access_key in self._WEAK_STORAGE_KEYS
                or self.storage_secret_key in self._WEAK_STORAGE_KEYS
            ):
                raise ValueError(
                    "AUTH_ENABLED=true but STORAGE_ACCESS_KEY / STORAGE_SECRET_KEY are still "
                    "the default 'minioadmin' credentials. Set strong values in .env."
                )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
