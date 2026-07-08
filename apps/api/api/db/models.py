"""SQLModel table definitions across ingestion, insights, and agentic domains."""

from datetime import UTC, datetime
from typing import Any

from openvideosearch_core.ids import generate_id
from sqlalchemy import JSON, Index, Text
from sqlmodel import Column, Field, SQLModel


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


# ── Ingestion ─────────────────────────────────────────────────────────────────


class MediaItem(SQLModel, table=True):
    __tablename__ = "media_item"

    id: str = Field(default_factory=generate_id, primary_key=True)
    kind: str = "video"  # video | audio | image
    title: str
    s3_key: str
    thumbnail_s3_key: str | None = None
    duration_sec: float = 0.0  # 0 for images
    language: str | None = None  # null for images
    # Mirrors IngestionStatus: pending | uploading | processing | transcribing |
    # extracting_frames | segmenting | embedding | video_summary | ready | failed
    status: str = "uploading"
    # Failure reason when status == "failed" (denormalized from the pipeline_run so the
    # media list/UI can show *why* without a second fetch). Null until/unless it fails.
    error_message: str | None = None
    user_id: str | None = Field(default=None, index=True)  # set when AUTH_ENABLED=true
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class PipelineRun(SQLModel, table=True):
    __tablename__ = "pipeline_run"

    id: str = Field(default_factory=generate_id, primary_key=True)
    media_id: str = Field(foreign_key="media_item.id")
    status: str = "running"  # running | completed | failed
    current_stage: str | None = None
    error_message: str | None = None
    # asr | frames | segmenting | embedding | video_summary | caption
    stages_run: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    started_at: datetime = Field(default_factory=_now)
    completed_at: datetime | None = None


# ── Insights ──────────────────────────────────────────────────────────────────


class VideoSummaryRecord(SQLModel, table=True):
    __tablename__ = "video_summary"

    id: str = Field(default_factory=generate_id, primary_key=True)
    media_id: str = Field(foreign_key="media_item.id")
    duration_sec: float = 0.0
    global_summary: str = Field(default="", sa_column=Column(Text))
    # list[{start_sec, end_sec, title, gist}] — semantic chapters, the agent-facing nav map
    chapters: list[Any] = Field(default_factory=list, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=_now)


# ── Agentic ───────────────────────────────────────────────────────────────────


class CollectionRecord(SQLModel, table=True):
    __tablename__ = "collection"

    id: str = Field(default_factory=generate_id, primary_key=True)
    name: str
    description: str = Field(default="", sa_column=Column(Text))
    user_id: str | None = Field(default=None, index=True)
    cover_media_id: str | None = None
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class CollectionMediaItem(SQLModel, table=True):
    __tablename__ = "collection_media"
    __table_args__ = (
        Index("ix_collection_media_unique", "collection_id", "media_id", unique=True),
    )

    id: str = Field(default_factory=generate_id, primary_key=True)
    collection_id: str = Field(foreign_key="collection.id", index=True)
    media_id: str = Field(foreign_key="media_item.id", index=True)
    added_at: datetime = Field(default_factory=_now)


class ThreadRecord(SQLModel, table=True):
    __tablename__ = "thread"

    id: str = Field(default_factory=generate_id, primary_key=True)
    title: str = ""
    user_id: str | None = Field(default=None, index=True)
    corpus_mode: str = "library"  # library | selected_media | collection
    corpus_media_ids: list[Any] = Field(default_factory=list, sa_column=Column(JSON))
    corpus_collection_id: str | None = None  # legacy single-collection field
    corpus_collection_ids: list[Any] = Field(default_factory=list, sa_column=Column(JSON))
    status: str = "idle"  # idle | busy
    active_run_id: str | None = None
    busy_since: datetime | None = None
    compaction_cursor_message_id: str | None = None
    summary_content: str | None = Field(default=None, sa_column=Column(Text))
    summary_updated_at: datetime | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    asset_counter: int = 0
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class AgentRunRecord(SQLModel, table=True):
    __tablename__ = "agent_run"

    id: str = Field(default_factory=generate_id, primary_key=True)
    thread_id: str = Field(foreign_key="thread.id", index=True)
    parent_run_id: str | None = Field(default=None, foreign_key="agent_run.id", index=True)
    agent_role: str  # orchestrator | searcher
    status: str = "pending"  # pending | running | completed | failed | interrupted | cancelled
    scope_snapshot: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    local_state: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_message: str | None = Field(default=None, sa_column=Column(Text))
    created_at: datetime = Field(default_factory=_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None


class MessageRecord(SQLModel, table=True):
    __tablename__ = "message"

    id: str = Field(default_factory=generate_id, primary_key=True)
    thread_id: str = Field(foreign_key="thread.id", index=True)
    run_id: str = Field(foreign_key="agent_run.id", index=True)
    sequence_number: int = Field(index=True)
    # user | assistant | tool_call | tool_result | agent_call | agent_result | system_event
    role: str
    content: str | None = Field(default=None, sa_column=Column(Text))
    content_parts: list[Any] = Field(default_factory=list, sa_column=Column(JSON))
    asset_ids: list[Any] = Field(default_factory=list, sa_column=Column(JSON))
    tool_name: str | None = None
    tool_call_id: str | None = None
    child_run_id: str | None = Field(default=None, foreign_key="agent_run.id")
    record_metadata: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column("metadata", JSON),
    )
    token_count_estimate: int | None = None
    compacted_to_asset_id: str | None = Field(default=None, foreign_key="asset.id")
    compaction_preview: str | None = Field(default=None, sa_column=Column(Text))
    compacted_asset_previews: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=_now)


class AssetRecord(SQLModel, table=True):
    __tablename__ = "asset"
    __table_args__ = (Index("ix_asset_thread_id_llm_ref", "thread_id", "llm_ref", unique=True),)

    id: str = Field(default_factory=generate_id, primary_key=True)
    thread_id: str = Field(foreign_key="thread.id", index=True)
    llm_ref: str | None = Field(default=None, index=True)
    produced_by_run_id: str | None = Field(default=None, foreign_key="agent_run.id", index=True)
    visibility: str = "thread"  # run | thread
    kind: str
    title: str = ""
    content_parts: list[Any] = Field(default_factory=list, sa_column=Column(JSON))
    content_text: str | None = Field(default=None, sa_column=Column(Text))
    content_uri: str | None = None
    record_metadata: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column("metadata", JSON),
    )
    status: str = "available"  # available | archived
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class RunEventRecord(SQLModel, table=True):
    __tablename__ = "run_event"

    id: str = Field(default_factory=generate_id, primary_key=True)
    run_id: str = Field(foreign_key="agent_run.id", index=True)
    sequence_number: int = Field(index=True)
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=_now)
