"""Asset store helpers for thread assets and per-run context residency."""

from datetime import UTC, datetime
from typing import Any

from api.db.models import AgentRunRecord, AssetRecord
from api.db.repositories.thread import ThreadRepository
from api.services.agent.asset_content import asset_has_images

try:
    import tiktoken

    _enc = tiktoken.get_encoding("cl100k_base")

    def estimate_tokens(value: str | list[Any] | dict[str, Any] | None) -> int:
        if value is None:
            return 0
        text = value if isinstance(value, str) else str(value)
        return max(1, len(_enc.encode(text)))

except Exception:

    def estimate_tokens(value: str | list[Any] | dict[str, Any] | None) -> int:
        if value is None:
            return 0
        text = value if isinstance(value, str) else str(value)
        return max(1, len(text) // 4)


_PREVIEW_CHARS = 600


class AssetStore:
    def __init__(self, repo: ThreadRepository) -> None:
        self._repo = repo

    async def create_asset(
        self,
        *,
        run: AgentRunRecord,
        kind: str,
        title: str = "",
        content_parts: list[Any] | None = None,
        content_text: str | None = None,
        content_uri: str | None = None,
        metadata: dict[str, Any] | None = None,
        visibility: str = "thread",
    ) -> AssetRecord:
        return await self._repo.create_asset(
            thread_id=run.thread_id,
            produced_by_run_id=run.id,
            visibility=visibility,
            kind=kind,
            title=title,
            content_parts=content_parts or [],
            content_text=content_text,
            content_uri=content_uri,
            metadata=metadata or {},
        )

    async def resolve_asset_ref(self, *, run: AgentRunRecord, asset_ref: str) -> AssetRecord:
        normalized_ref = asset_ref.strip()
        asset = await self._repo.get_asset_by_llm_ref(
            thread_id=run.thread_id,
            llm_ref=normalized_ref,
        )
        if asset is None:
            raise ValueError(f"Asset {normalized_ref} does not exist in this thread")
        await self._get_allowed_asset(run=run, asset_id=asset.id)
        return asset

    async def resolve_asset_refs(self, *, run: AgentRunRecord, asset_refs: list[str]) -> list[str]:
        asset_ids: list[str] = []
        for asset_ref in asset_refs:
            asset = await self.resolve_asset_ref(run=run, asset_ref=asset_ref)
            asset_ids.append(asset.id)
        return asset_ids

    async def load_asset_ref(self, *, run: AgentRunRecord, asset_ref: str) -> AssetRecord:
        """Load an asset by ref so it can be returned as a tool result in the current turn.

        Does not mutate the originating message. The originating tool_result or user
        attachment keeps its compacted placeholder, which serves as a breadcrumb in
        the timeline. The full content reaches the model via the tool return at the
        current position.
        """
        asset = await self.resolve_asset_ref(run=run, asset_ref=asset_ref)
        return await self.load_asset(run=run, asset_id=asset.id)

    async def load_asset(self, *, run: AgentRunRecord, asset_id: str) -> AssetRecord:
        """Authorization-checked load. Returns the asset for the caller to render."""
        return await self._get_allowed_asset(run=run, asset_id=asset_id)

    async def unload_asset_refs(
        self, *, run: AgentRunRecord, asset_refs: list[str]
    ) -> dict[str, str]:
        """Unload by ref. Returns {asset_ref: preview} for each successfully unloaded asset.

        The preview is the same text written to the DB row, so the loop's in-place native
        edit and the persisted compaction agree on a single preview string.
        """
        asset_ids = await self.resolve_asset_refs(run=run, asset_refs=asset_refs)
        unloaded = await self.unload_assets(run=run, asset_ids=asset_ids)
        preview_by_id = dict(unloaded)
        unloaded_ids = [asset_id for asset_id, _ in unloaded]
        unloaded_assets = await self._repo.list_assets_by_ids(unloaded_ids)
        refs_by_id = {asset.id: self.llm_ref(asset) for asset in unloaded_assets}
        return {
            refs_by_id[asset_id]: preview_by_id[asset_id]
            for asset_id in unloaded_ids
            if asset_id in refs_by_id
        }

    async def unload_assets(
        self, *, run: AgentRunRecord, asset_ids: list[str]
    ) -> list[tuple[str, str]]:
        """Compact each asset's inline message to a preview, freeing context space.

        Returns (asset_id, preview) pairs for the assets actually unloaded.
        """
        unloaded: list[tuple[str, str]] = []
        for asset_id in asset_ids:
            asset = await self._get_allowed_asset(run=run, asset_id=asset_id)
            tool_result_msg = await self._repo.find_tool_result_for_asset(
                thread_id=run.thread_id, asset_id=asset_id
            )
            if tool_result_msg is not None:
                preview = _make_preview(tool_result_msg.content)
                await self._repo.compact_message(
                    tool_result_msg.id, asset_id=asset_id, preview=preview
                )
                unloaded.append((asset_id, preview))
                continue
            user_msg = await self._repo.find_user_message_for_asset(
                thread_id=run.thread_id, asset_id=asset_id
            )
            if user_msg is not None:
                content = asset.content_text or str(asset.content_parts)
                preview = _make_preview(content)
                await self._repo.compact_user_attachment(
                    user_msg.id, asset_id_str=str(asset_id), preview=preview
                )
                unloaded.append((asset_id, preview))
        return unloaded

    async def make_thread_visible(self, asset_ids: list[str]) -> list[AssetRecord]:
        return await self._repo.make_assets_thread_visible(asset_ids)

    async def manifest_for_run(self, *, run: AgentRunRecord) -> list[dict[str, Any]]:
        """List assets the model should know about but that are not currently inline.

        Excludes assets whose full content is live in the active window (after the
        compaction cursor). Assets from archived messages always appear here so the
        model can fetch them via fetch_assets if needed.
        Includes compacted assets (model may want to re-expand).
        """
        thread = await self._repo.get_thread(run.thread_id)
        cursor_message_id = thread.compaction_cursor_message_id if thread else None

        inline_ids = await self._repo.list_inline_asset_ids(
            run.thread_id, cursor_message_id=cursor_message_id
        )
        compacted_ids = await self._repo.list_compacted_asset_ids(run.thread_id)
        thread_assets = await self._repo.list_thread_assets(thread_id=run.thread_id)
        ordered = sorted(thread_assets, key=lambda a: a.created_at)
        return [
            self._manifest_entry(asset)
            for asset in ordered
            if asset.id not in inline_ids or asset.id in compacted_ids
        ]

    @staticmethod
    def llm_ref(asset: AssetRecord) -> str:
        if asset.llm_ref is None:
            raise ValueError("Asset is missing an LLM ref")
        return asset.llm_ref

    async def _get_allowed_asset(self, *, run: AgentRunRecord, asset_id: str) -> AssetRecord:
        asset = await self._repo.get_asset(asset_id)
        if asset is None or asset.status != "available":
            asset_ref = asset.llm_ref if asset is not None else str(asset_id)
            raise ValueError(f"Asset {asset_ref} is not available")
        if asset.thread_id != run.thread_id:
            raise PermissionError(f"Asset {self.llm_ref(asset)} does not belong to this thread")
        if asset.visibility == "thread" or asset.produced_by_run_id == run.id:
            return asset
        raise PermissionError(f"Asset {self.llm_ref(asset)} is not visible to this run")

    def _manifest_entry(self, asset: AssetRecord) -> dict[str, Any]:
        return {
            "ref": self.llm_ref(asset),
            "kind": asset.kind,
            "title": asset.title,
            "modality": self._modality(asset),
            "created_ago": _relative_age(asset.created_at),
            "metadata": asset.record_metadata,
        }

    def _modality(self, asset: AssetRecord) -> str:
        if asset_has_images(asset):
            if asset.content_text or len(asset.content_parts) > 1:
                return "multimodal"
            return "image"
        if asset.content_uri and not asset.content_text:
            return "pointer"
        return "text"


def _make_preview(content: str | None) -> str:
    if not content:
        return ""
    return content[:_PREVIEW_CHARS]


def _relative_age(moment: datetime) -> str:
    now = datetime.now(UTC).replace(tzinfo=None)
    if moment >= now:
        return "just now"
    delta = (now - moment).total_seconds()
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    return f"{int(delta // 86400)}d ago"
