# OpenVideoSearch — Design Decisions

The decisions that shape OVS: the **vision** behind each, **why** it was chosen, and the
**consequences** it forces on the rest of the system. This is the "why" layer above the code and
`CLAUDE.md` (which cover the "what" and "how"). When a decision and the code disagree, the code is
the truth — fix this doc.

Format per entry: **Decision → Why → Consequences → Pointers.** Grouped by theme. Living document.

---

## A. Product vision

### A1. Understand the video *before* the question is asked
**Decision.** Do the expensive comprehension work at **ingestion** (VLM captions every segment, a
hierarchical summarizer builds a navigable `VideoSummary`), not at query time. *"The best time to
understand a video is before the question is asked."*
**Why.** Most tools search transcripts at query time and miss visual + cross-segment meaning.
Pre-computing understanding makes multi-hour, cross-media, judgment questions answerable.
**Consequences.** A heavy per-kind ingestion DAG; `VideoSummary` (global summary + chapters) is the
agent's orientation context; query latency is reasoning/output-gen bound, not indexing bound.
**Pointers.** README "What it does"; `services/pipeline/dag.py`; `services/agent/`.

### A2. Grounded answers with exact timestamp citations
**Decision.** Every answer cites `seek://<media>/<sec>` links to the source moment.
**Why.** Trust. An answer about a 3-hour recording is only useful if you can jump to the evidence.
**Consequences.** Citation format is a first-class output contract; `read_span` emits `[t=Ns]`
anchors. Images have no timeline → cited by title, not timestamp.

### A3. Two deployment modes: self-hosted (MIT) and hosted
**Decision.** One codebase serves both. Auth is **off by default**; `AUTH_ENABLED=true` activates
JWT + per-user scoping (issued by the separate OVS-Platform service).
**Why.** OSS adoption (bring your own infra/keys) + a managed path with no ops.
**Consequences.** Every by-id route is owner-scoped; `LOCAL_USER_ID` when auth is off.

---

## B. Conversation & memory model  ★ (the headline vision)

### B1. A conversation is not tied to a run — it reads like one continuous human conversation
**Vision.** There are no "turns" from the model's point of view. There is **one continuous
conversation** the model reasons over end to end, the way a human would. A "run" is an
implementation unit (one user message → one orchestrator execution); it is **not** a boundary the
model should perceive.
**Why.** Humans don't reset their understanding each message. Tying memory/behavior to a run makes
the agent forget or behave differently across turns — which is wrong for a long, multi-question
session over the same corpus.
**Consequences — the load-bearing one: *cross-run and in-run must not behave very differently.***
- History is **replayed in full** each run (`replay_native`), so run N+1's array extends run N's —
  continuous, and prompt-cache-friendly.
- **Images** must be visible the same way in-run and cross-run → drives continuous-vision (B3).
- **Eviction** uses the *same two mechanisms* whether within a run or across runs: the compaction
  cursor advancing, or the agent choosing to `unload`. **No turn-boundary drop. No "keep last N"
  heuristic.** (See E1 — bet on model autonomy.)
- Anything that behaves differently across a run boundary is a bug to reconcile, not a feature.
**Pointers.** `agent_executor.py` replay sites; roadmap "cross-session memory" extends this beyond a
single thread.

### B2. The per-call wrapper is not part of the conversation
**Decision.** System prompt + tool schemas + the budget/asset/scope **status tail** are attached
fresh for **every model call**, never stored as messages, never compacted. The conversation body
(user/assistant/tool rows) is the only thing that persists and compacts.
**Why.** Instructions and tools are the *frame around* the conversation, not part of it. Keeping them
out of the persisted/compacted stream keeps the cacheable prefix stable and the conversation clean.
**Consequences.** Structure per call = `[system head] + [conversation body (compactable)] +
[user prompt] + [status tail suffix]`. The system message is never duplicated across runs.
**Pointers.** `runtime/agent.py` (`_build_messages`, `build_status_tail`).

### B3. Continuous vision — images persist across runs as images, never as text
**Decision.** Any image the agent saw (zoom_clip frames, fetched images, user attachments) stays
visible — as `image_url` blocks, **never base64-as-text** — for as long as it's in the live window,
in-run and cross-run, evicted only by the cursor or `unload`.
**Why.** Direct consequence of B1. A model that saw a frame in turn 1 should still see it in turn 2,
like a human who was shown a photo.
**Consequences.** zoom_clip frames become **first-class image assets** (F4); `replay_native`
rehydrates image-bearing tool results across runs; image token cost is counted honestly.
**Pointers.** `context_builder.replay_native`.

---

## C. Inline-first compaction (the research thesis)

### C1. Tool results live inline; compaction is a reversible per-message toggle
**Decision.** A tool writes its full content into the `tool_result` message at its natural position.
Under context pressure the message is **not** moved or rewritten — it's *marked*
(`compacted_to_asset_id` + a preview breadcrumb); a durable `AssetRecord` holds the body. The
renderer shows the preview when marked, full content when not.
**Why.** The surveyed OSS harnesses all *lose* past tool results (placeholder, summary, server-side
delete) or recall them only by fuzzy similarity search with no breadcrumb. A search agent that
compares results across turns needs exact, provenance-preserving recall.
**Consequences.**
- **Reference-addressable recall**: `fetch_assets("asset_42")` — exact id, no similarity miss.
- **Breadcrumb at origin**: the compacted message stays in the timeline as a marker.
- **Second tier**: a compaction cursor advances past the oldest messages → one dense summary;
  behind it, even breadcrumbs stop rendering and the **manifest** advertises fetchable assets.
**Pointers.** `asset_store.py`; `MessageRecord` compaction fields.

### C2. The KV cache is a resource the model reasons about
**Decision.** Tell the model in its system prompt that `unload_assets` breaks the prompt cache at the
oldest unloaded position — so **batch unloads, never more than once per turn**.
**Why.** Reversible compaction lets the model manage its own memory; cache economics are real money.
**Consequences.** `unload_assets` is `mutates_context`; the prompt carries the batching rule.

### C3. Why this earns its complexity *here* specifically
**Decision.** Accept the inline-first cost because OVS is a **conversational search agent**, not a
coding agent.
**Why.** Coding agents have small, idempotent file outputs (path-and-read suffices). Search agents
have large, non-idempotent outputs (search pages, frame analyses) and reason by *comparing results
across turns* — where exact recall + breadcrumbs are load-bearing, not conveniences.

### C4. Compaction sheds to a token target, not a message count
**Decision.** Compaction keeps the most-recent messages whose tokens fit `ratio × trigger`
(`AGENT_COMPACTION_SHED_TO_RATIO`, default 0.6) and summarizes the rest; `keep_recent` is a floor for
continuity. The trigger stays at the input ceiling (`window − 2×reserve`); the shed **target sits
below it** (hysteresis).
**Why.** A fixed message count can keep an arbitrarily large region — one oversized message leaves
the context near the trigger and re-compacts immediately (churn). A token target bounds what
survives; the trigger→target gap is the headroom before compaction can fire again.
**Consequences.** `target < trigger` is enforced (ratio < 1). The hard input backstop stays at
`window − 2×reserve` — load-bearing: it guarantees `max_completion = window − input − reserve ≥
reserve`, so output room is never starved.
**Pointers.** `services/agent/compaction.py` (`_token_split`); `token_budget.usable_input_budget`.

---

## D. Agent architecture

### D1. Custom from-scratch agent loop (migrated off pydantic-ai)
**Decision.** Own the loop.
**Why.** Context-window transparency, predictable compaction, explicit asset lifecycle — none of
which a generic framework exposes.
**Consequences.** We maintain the loop (`runtime/agent.py`), the dispatcher, the message format, and
replay; in exchange compaction/assets/budget are first-class and inspectable.

### D2. Two-tier: orchestrator plans + answers, searcher retrieves + distills
**Decision.** An orchestrator writes the user-facing answer; a `run_searcher_subagent` child does
heavy retrieval and hands back a compact `answer` + timestamped `findings` ledger.
**Why.** Thread hygiene (retrieval debris dies with the child), parallel fan-out, vision-bulk
isolation, focused clean context per sub-task.
**Consequences.** Searcher child runs are **stateless** (no history) — the *one* intentional place
in-run ≠ cross-run, justified because isolation is the point (contrast B1). The handoff is
`answer + findings + asset_refs + gaps`.
**Pointers.** README "Query".

### D3. Unified orchestrator — it can also retrieve directly
**Decision.** Give the orchestrator the searcher's retrieval tools (`hybrid_search`, `find_mentions`,
`read_span`, `zoom_clip`) and let it **decide per question** whether to go direct or delegate. Flag
`AGENT_ORCHESTRATOR_DIRECT_TOOLS` (default on) enables A/B testing vs the pure two-tier baseline.
**Why.** Always-delegate is pure overhead for a focused single-media question. The model should adapt
to the *question*, not a fixed routing rule (E1).
**Consequences.** A decision-rule in the prompt ("do it yourself if a couple of calls settle it;
delegate when big/parallel/debris-heavy"); the searcher stays for heavy/parallel work; direct
retrieval writes thread-visible assets (more reason for B3 + C1 to be solid).
**Pointers.** `services/agent/video_agents.py`; `.env` `AGENT_ORCHESTRATOR_DIRECT_TOOLS`.

### D4. Prompt: auto-attached context is machine-generated, not the user speaking
**Decision.** Both orchestrator and searcher prompts explicitly label the per-call status tail
(budget, asset list, scope snapshot) as **machine-generated context**, not a user message, and
forbid the model from acknowledging, quoting, or replying to it. The orchestrator prompt also opens
with an override directive: *"Answer the user's actual question. Never reply that you have already
answered."*
**Why.** Without this framing, the model treats inline tool results and status annotations as parts
of its own prior responses and deflects with "I already answered this" — never synthesizing an
answer. The status tail is machine-injected into the conversation array; the model needs an explicit
signal to distinguish it from the user.
**Consequences.** The status tail framing is load-bearing in both prompts — do not remove it or
merge the tail into the user message.
**Pointers.** `services/agent/video_agents.py` — `ORCHESTRATOR_INSTRUCTIONS`,
`SEARCHER_INSTRUCTIONS` ("Auto-attached context — NOT the user speaking" section).

### D5. Coherence: one verb per tool, a fixed retrieval pipeline, explicit stop conditions
**Decision.** Each tool has one job (route/orient/find/enumerate/read/verify/manage); the searcher
follows orient→locate→read→verify→answer; `zoom_clip` **confirms** a located moment (≤5 frames) and
only **discovers** as a last resort for purely-visual content; stop as soon as answerable, record
uncertainty in `gaps`; delegate each sub-question once, trust the handoff.
**Why.** Over-exploration (repeated scout calls, re-delegation on a small scope) is a behavioral
failure, not a tooling gap. Prompt-level rules are the right fix.
**Consequences.** Frame cap 5; no scan-by-zoom; `scout_corpus` is for routing, not reading.
**Pointers.** `services/agent/video_agents.py` — `SEARCHER_INSTRUCTIONS`.

### D6. Bounded termination — shared per-question budget, absence is an answer, frames for visual Qs
**Decision.** One tool-call budget is shared across the orchestrator **and every searcher it spawns**
(`AGENT_MAX_QUESTION_TOOL_CALLS`, default 50); at the limit all agents wind down to a final answer.
Absence is a valid answer — a couple of passes that don't surface a detail conclude it is NOT present
(record in `gaps`); no synonym-looping, no re-delegating to re-hunt it. But the transcript is words
only: questions about on-screen action/motion/objects/appearance **must** inspect frames
(`zoom_clip`), never answer from transcript alone.
**Why.** The runaway case was *cross-searcher* — the orchestrator re-delegated to hunt an absent
event while searchers looped `find_mentions` over morphological variants (89 tool calls on a 16-min
video). A per-run cap can't see across searchers; only a shared budget can. Separately, a blanket
"reason from the transcript" rule silently suppressed frame inspection and tanked visual-question
accuracy — hence the explicit visual obligation.
**Consequences.** The budget is a backstop, not a ration — well-behaved questions never approach it
(prompt rules settle most in 2–3 reads); latency on hard questions roughly halved.
**Pointers.** `video_agents.py` (`SEARCHER_INSTRUCTIONS`, `ORCHESTRATOR_INSTRUCTIONS`);
`video_agent_deps.py` (`QuestionToolBudget`); `runtime/agent.py`.

---

## E. Operating philosophy

### E1. Bet on model intelligence over hardcoded heuristics
**Vision.** When the choice is a hardcoded gate vs. giving the model the full tool surface + a clear
prompt rule, choose the latter.
**Why.** More flexible; adapts to the actual question, not a proxy. A single-media question can be a
huge sweep; a multi-media one can be a quick lookup.
**Consequences.** Option B over scope-gating (D3); window-bounded vision with no frame ceiling (B3);
decision rules in prompts, not `if` branches. This is a recurring tie-breaker across the system.

### E2. Simplicity & surgical change
**Decision.** Minimum code; no speculative features/abstractions; touch only what the task needs;
match existing style.
**Consequences.** Plans precede multi-step work; dead code is flagged not deleted.
**Pointers.** `CLAUDE.md` §1–4.

---

## F. Media & multimodal model

### F1. One `MediaItem`, three kinds, per-kind DAG
**Decision.** Every upload is `kind ∈ {video, audio, image}`; the DAG dispatches a per-kind stage
list. Audio reuses every video stage except frames/VLM; an image is modeled as a single frame +
single segment.
**Why.** Maximal reuse of the frame/segment/embedding/search machinery; one mental model.
**Consequences.** Search spans all kinds; results carry `media_kind`.
**Pointers.** `services/pipeline/dag.py`.

### F2. Images are only perceived in user/system messages — never tool-role
**Decision.** Relocate vision-tool image output into a trailing **user** message (text breadcrumb
left in the tool result for pairing).
**Why.** OpenAI-style APIs vision-encode only user/system content; a tool-role image is accepted but
silently ignored. This is the portable lowest common denominator.
**Consequences.** The relocation step in the loop and in `replay_native`; persisted tool text holds
a `[N image(s)]` placeholder, never base64.
**Pointers.** `runtime/agent.py` relocation logic.

### F3. Time-based segment grid — index visuals even without speech
**Decision.** Build segments over the **full media duration**, not only where ASR produced words.
A window with frames-but-no-speech becomes a **visual-only** segment. ASR is fail-loud for *audio*,
tolerant (empty allowed) for *video*.
**Why.** Silent/sparse-speech video (gameplay, b-roll) was leaving stretches unindexed — the agent
blind to those spans. A video with no audio track must still be searchable.
**Consequences.** Ground-truth duration is probed at ingestion; visual-only segments have empty
transcript; downstream is tolerant of empty transcript.
**Pointers.** `stages/segment_enrich.py`, `stages/asr.py`, `dag.py`.

### F4. Frames are first-class image assets (decode once, store pixels)
**Decision.** `zoom_clip` stores decoded frames as image `content_parts` in the asset — the same
model as every other image asset.
**Why.** Uniformity (one asset model for all images) + free cross-run vision (B3) + decode-once
beats re-running ffmpeg on every replay. The base64 lives in the asset, never in replayed text.
**Consequences.** Frames rehydrate via the normal image path; cost is asset-table growth
(TOAST-handled; swappable to object-storage-keyed parts later behind the same interface).
**Pointers.** `stages/frames.py`; `asset_store.py`.

---

## G. Model configuration

### G1. Class-based config — name protocols, never vendors
**Decision.** Each model is an independent `BASE_URL / API_KEY / MODEL` triplet for a *protocol*
(OpenAI-compatible chat/embeddings/transcriptions, Cohere-compatible rerank). No provider enums, no
cross-section fallbacks.
**Why.** Any endpoint (OpenAI, Vertex shim, vLLM, Cohere, local inference service) is just an instance you
point a URL at. Swapping a model is a config change, never a code change.
**Consequences.** Reasoning models supported via `--reasoning-parser`; `EMBED_DIM` must match
Milvus.
**Pointers.** README "Models"; `.env.example`.

### G2. Input and output token limits are independent
**Decision.** Never assume `context_window == input + output`. Each call gets all remaining input
room minus a reserve that guarantees the answer always has space; output is capped separately.
**Why.** Some providers have very asymmetric windows (e.g. ~1M in / 64k out); conflating them
crashes the call.
**Consequences.** `AGENT_MAX_OUTPUT_TOKENS` distinct from `AGENT_CONTEXT_WINDOW_TOKENS`; the budget
recomputes per call.

### G3. On reasoning models, the token cap must hold thinking *and* visible output
**Decision.** When a model thinks, `max_tokens` covers thinking AND the visible answer — so the API
ceiling is set well above the visible target. Ingestion calls send a flat cap
(`VLM_INGESTION_MAX_OUTPUT_TOKENS`, default 8192) sitting above the proportional summary target
(`VIDEO_SUMMARY_MAX_OUTPUT_TOKENS`, default 4096).
**Why.** Giving the whole budget to the target length lets thinking exhaust it and truncate the
visible output to **empty** — empty window summaries cascaded into empty/garbage global summaries on
Gemini Flash with `reasoning_effort`.
**Consequences.** The visible target is a prompt instruction; the API cap is a separate, larger
ceiling. Harmless on non-reasoning models (it is an upper bound).
**Pointers.** `services/pipeline/stages/video_summary.py` (`_llm_call`); `config.py`.

---

## H. Retrieval

### H1. Hybrid search, reranker-optional, enumeration distinct from ranking
**Decision.** Dense + BM25 (RRF) with optional cross-encoder rerank. `hybrid_search` = top-N by
meaning; `find_mentions` = exhaustive exact-term (counting/listing). Result count is decoupled from
whether a reranker exists.
**Why.** Different questions need ranking vs enumeration; the pipeline shape shouldn't change when a
reranker is absent.
**Consequences.** `read_span` for reading a range; reranker `auto/off/required` modes.

### H2. Compact search payloads — inline preview only, body on demand
**Decision.** `hybrid_search` results use `include_content=False` on the asset payload (the full
body is addressable via `fetch_assets`; only a snippet renders inline). Snippet cap: 1400 chars per
segment. Internal storage keys (`frame_keys`) and `segment_id` are dropped from result items.
**Why.** Without this, a single search call can emit tens of thousands of tokens: internal S3 paths
the agent never uses, double-serialized content, and long snippets × top-N results compound the
total. At that size the context window fills after a handful of retrievals.
**Consequences.** The agent gets compact routing information per result (snippet + timestamps +
relevance score) and fetches the full body only when needed. Internal paths are plumbing — they
serve no purpose in the tool response.
**Pointers.** `services/agent/video_retrieval_tools.py` — `hybrid_search`, `_asset_tool_payload`.

---

## I. Engineering & ops constraints

**Decision.** No Alembic (`SQLModel.metadata.create_all`; `down -v` to rebuild). The arq worker is a
separate process (no hot-reload — restart after pipeline edits). `text_delta` events are Redis-only,
never persisted. `uv add` only; never hand-edit `pyproject.toml`. The human handles all git commits.
**Why.** Pre-launch with disposable data; clean separation of ingestion from the API; deterministic
deps.
**Consequences.** Schema changes = add model + restart; re-ingest after pipeline changes; the
quality gates in `CLAUDE.md` run before every PR.

### I.2. Transcode: download source to disk before encoding
**Decision.** Stream the raw upload to a local temp file (1 MB chunks) before starting ffmpeg, then
encode from disk. After encoding, probe the output duration and raise if it is < 98% of the source
duration.
**Why.** Passing a presigned URL directly to ffmpeg holds an HTTP connection open for the full
minutes-long re-encode. A dropped connection → silent EOF → exit code 0 → the truncated output
overwrites the source in-place — irrecoverable. Download-first eliminates the HTTP drop vector; the
truncation guard catches any remaining case before the overwrite happens.
**Consequences.** The worker needs local temp disk proportional to one source file per concurrent
transcode job. The guard raises on truncation → transcode is skipped → original left untouched →
ingestion continues (browser playback may be degraded, data is intact).
**Pointers.** `stages/transcode.py` — `_download_to_file`, `_normalize_to_mp4`.

### I.3. Resilient model calls: max_retries=5
**Decision.** Construct the model client with `max_retries=5` (SDK default was 2).
**Why.** The SDK does exponential backoff and honors `Retry-After`, so bumping retries absorbs
transient provider rate-limiting that resolves within seconds — free resilience at no accuracy cost.
**Consequences.** Worst-case call latency grows under sustained throttling, but transient 429s no
longer fail runs outright.
**Pointers.** `services/agent/runtime/llm_client.py`.

---

## J. Evaluation philosophy

**Decision.** Evaluation is kept deliberately small — Phoenix traces cover path/step inspection, so
eval only needs to answer *how accurate*.
- Accuracy scoring is based on verifiable answers (MCQ letter match or exact substring). No LLM
  judge, no trajectory framework.
- Accuracy reports are dated and carry the `run_id` so any answer can be traced in Phoenix.
- The unit test suite (`apps/api/tests`, `packages/core/tests`) guards security-critical paths
  (tenant isolation, corpus scoping) and core pipeline logic. Integration tests use an in-memory
  SQLite DB — no Docker required.
**Why.** Trajectory assertions + calibrated judges are best practice for agent eval in general, but
overkill here: Phoenix covers the trace inspection those metrics would surface, and the stated
metric is accuracy. Start small; add only when a real need appears.
