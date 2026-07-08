"""Thread compaction for long-running asset-native conversations."""

from api.db.models import AgentRunRecord, AssetRecord, MessageRecord, ThreadRecord
from api.db.repositories.thread import ThreadRepository
from api.services.agent.agent_tracing import agent_span, set_agent_attributes, set_payload_attribute
from api.services.agent.asset_store import AssetStore
from api.services.agent.context_builder import render_message
from api.services.agent.llm_model import build_model
from api.services.agent.runtime import Agent, UsageLimits
from api.services.agent.token_budget import TokenCounter

COMPACTION_INSTRUCTIONS = """\
You compact an OpenVideoSearch agent thread.

Assets use short refs like asset_1. Their body is only in-model while expanded; after unload,
only the ref and metadata remain unless the model fetches again. The thread summary must not
read like photographic memory of asset bodies that are not guaranteed loaded.

Preserve: durable facts, user goals, decisions, unanswered questions, and which asset refs matter.
When something important lived only inside an asset, say it is "in asset_N" (or "was in asset_N"),
not as if that text is still present.

Good vs bad (style only; do not copy verbatim):
- BAD: "asset_3 states revenue was $12M and lists the EMEA breakdown in paragraph two."
- GOOD: "User asked about revenue; details are in asset_3 (fetch again if needed)."

- BAD: "We quoted the full safety checklist from asset_1."
- GOOD: "Discussion referenced asset_1 for the safety checklist; treat loaded content as ephemeral."

Keep the result concise but specific enough for future turns.
"""


class CompactionService:
    """Summarize older messages once the active thread history gets too large."""

    def __init__(self, repo: ThreadRepository, settings) -> None:
        self._repo = repo
        self._settings = settings
        self._tokens = TokenCounter(settings)

    async def maybe_compact(
        self,
        *,
        thread: ThreadRecord,
        run: AgentRunRecord,
    ) -> dict:
        active_window = await self._repo.list_messages_after_cursor(
            thread_id=thread.id,
            cursor_message_id=thread.compaction_cursor_message_id,
        )
        min_messages = self._settings.agent_compaction_min_messages
        keep_recent = self._settings.agent_compaction_keep_recent_messages
        if len(active_window) <= min_messages:
            return {"compacted": False, "reason": "message_count_below_threshold"}

        token_estimate = sum(self._tokens.count_message(m) for m in active_window)
        # One trigger for run-start and mid-run: the input ceiling (window − 2×reserve). The
        # agent's budget-status tier warns it to self-unload before this line is reached.
        trigger_tokens = self._tokens.usable_input_budget()
        if token_estimate < trigger_tokens:
            return {
                "compacted": False,
                "reason": "token_estimate_below_threshold",
                "token_estimate": token_estimate,
                "trigger_tokens": trigger_tokens,
            }

        # Oldest messages are summarized; the most-recent ones stay verbatim. Shed to a TOKEN
        # target below the trigger (hysteresis), not a fixed message count — a single oversized
        # message can't keep the kept region near the trigger and re-churn. Snap to a turn
        # boundary: native replay must never keep a tool result (or agent_result) whose
        # originating assistant/agent_call was compacted, or replay orphans a tool_use and the
        # API rejects it.
        target = int(self._settings.agent_compaction_shed_to_ratio * trigger_tokens)
        split = self._snap_to_turn_boundary(
            active_window, self._token_split(active_window, target, keep_recent)
        )
        messages_to_compact = active_window[:split]
        if not messages_to_compact:
            return {"compacted": False, "reason": "no_messages_to_compact"}

        summary = await self._summarize(
            thread=thread,
            run=run,
            prior_summary=thread.summary_content,
            messages_to_compact=messages_to_compact,
        )
        cursor = messages_to_compact[-1]
        await self._repo.update_thread_compaction(
            thread_id=thread.id,
            summary_content=summary,
            cursor_message_id=cursor.id,
        )
        return {
            "compacted": True,
            "cursor_message_id": str(cursor.id),
            "message_count": len(messages_to_compact),
            "token_estimate": token_estimate,
        }

    async def compact_prior_turns(self, *, thread: ThreadRecord, run: AgentRunRecord) -> str | None:
        """Mid-run variant: summarize the prior turns (everything before the current run),
        keeping `keep_recent` verbatim, and advance the cursor. The current run is excluded — it
        is protected as the in-flight turn. Forced: the caller already knows the live context is
        over the ceiling, so there is no threshold gate. Returns the new summary, or None if there
        is nothing summarizable before the current run.
        """
        active_window = await self._repo.list_messages_after_cursor(
            thread_id=thread.id,
            cursor_message_id=thread.compaction_cursor_message_id,
        )
        prior = [m for m in active_window if m.run_id != run.id]
        keep_recent = self._settings.agent_compaction_keep_recent_messages
        # Forced shed to a token target. The caller keeps the current run verbatim, so bound the
        # kept PRIOR region by the target minus what the current run already costs — a token
        # budget (not a message count) so a heavy prior message can't block reclaiming enough.
        trigger_tokens = self._tokens.usable_input_budget()
        target = int(self._settings.agent_compaction_shed_to_ratio * trigger_tokens)
        current_tokens = sum(
            self._tokens.count_message(m) for m in active_window if m.run_id == run.id
        )
        split = self._snap_to_turn_boundary(
            prior, self._token_split(prior, target - current_tokens, keep_recent)
        )
        messages_to_compact = prior[:split]
        if not messages_to_compact:
            return None
        summary = await self._summarize(
            thread=thread,
            run=run,
            prior_summary=thread.summary_content,
            messages_to_compact=messages_to_compact,
        )
        await self._repo.update_thread_compaction(
            thread_id=thread.id,
            summary_content=summary,
            cursor_message_id=messages_to_compact[-1].id,
        )
        return summary

    def _token_split(self, window: list[MessageRecord], budget_tokens: int, min_keep: int) -> int:
        """Split index for a token-budgeted shed: window[split:] is the most-recent suffix whose
        tokens fit `budget_tokens` (but always at least `min_keep` messages); window[:split] is
        summarized. A token budget — not a message count — bounds the kept region, so one
        oversized message can't leave it near the trigger and cause re-compaction churn."""
        kept = 0
        split = len(window)
        for i in range(len(window) - 1, -1, -1):
            t = self._tokens.count_message(window[i])
            # Always keep the newest message; then stop before one that would bust the budget.
            if split < len(window) and kept + t > budget_tokens:
                break
            kept += t
            split = i
        # Floor: never keep fewer than min_keep recent messages, even if the budget is tiny.
        return min(split, max(0, len(window) - min_keep))

    @staticmethod
    def _snap_to_turn_boundary(window: list[MessageRecord], split: int) -> int:
        """Move `split` right so the kept region (window[split:]) starts at a turn boundary.

        A kept region must not begin with a `tool_result`/`agent_result` whose producing
        assistant/agent_call is in the compacted span — that would orphan the pair on replay.
        Advancing the split folds those orphaned results into the compacted span.
        """
        split = max(0, min(split, len(window)))
        while split < len(window) and window[split].role in {"tool_result", "agent_result"}:
            split += 1
        return split

    async def _summarize(
        self,
        *,
        thread: ThreadRecord,
        run: AgentRunRecord,
        prior_summary: str | None,
        messages_to_compact: list[MessageRecord],
    ) -> str:
        # Percentage-based output target: 20% of input tokens, minimum 256. The floor is
        # above the old 150 because the summarizer runs against a reasoning-capable model;
        # even with thinking forced off below, a slightly larger floor avoids truncated
        # summaries on borderline models.
        input_token_count = sum(self._tokens.count_message(m) for m in messages_to_compact)
        target_tokens = max(
            256, int(input_token_count * self._settings.agent_compaction_summary_ratio)
        )

        # Pre-fetch all asset refs and content in a single query.
        all_asset_ids: list[str] = [
            str(aid) for message in messages_to_compact for aid in (message.asset_ids or [])
        ]
        all_assets = await self._repo.list_assets_by_ids(all_asset_ids)
        asset_refs_by_id: dict[str, str] = {str(a.id): AssetStore.llm_ref(a) for a in all_assets}
        assets_by_id: dict[str, AssetRecord] = {str(a.id): a for a in all_assets}

        # Text-only summary. The compaction model writes prose, so it never needs the raw
        # image pixels — feeding asset images here is both unnecessary and a token bomb:
        # a handful of full-resolution frames as image_url blocks ballooned one call to
        # ~248k tokens. Assets are referenced by ref (and were already described in the
        # assistant turns); a future turn can fetch_assets again if it needs the pixels.
        sections: list[str] = [
            "# Existing Thread Summary",
            prior_summary or "(none)",
            "",
            "# Messages To Compact",
        ]
        for message in messages_to_compact:
            rendered = render_message(message, asset_refs_by_id, assets_by_id)
            if rendered:
                sections.append(rendered)
        sections.extend(["", "# Output", "Write the updated thread summary."])
        prompt = "\n".join(sections)

        agent = Agent(
            build_model(self._settings),
            output_type=str,
            instructions=COMPACTION_INSTRUCTIONS,
        )
        with agent_span(
            self._settings,
            "agent.compaction_model_call",
            kind="LLM",
            attributes={
                "run_id": str(run.id),
                "thread_id": str(thread.id),
                "llm.model_name": _model_name(self._settings),
                "message_count": len(messages_to_compact),
                "input_token_estimate": input_token_count,
                "target_output_tokens": target_tokens,
            },
            input_value=(
                f"Compacting {len(messages_to_compact)} messages (~{input_token_count} tokens)"
            ),
        ) as span:
            result = await agent.run(
                prompt,
                usage_limits=UsageLimits(request_limit=2),
                # Force thinking OFF for compaction — summarization needs no scratchpad, and
                # reasoning here is pure latency/cost. chat_template_kwargs is vLLM's documented
                # disable switch; llm_client routes it via extra_body and drops it for
                # OpenAI-native. We deliberately do NOT pass reasoning_effort here.
                model_settings={
                    "max_completion_tokens": target_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            set_payload_attribute(self._settings, span, "output.value", result.output)
            usage = result.usage()
            set_agent_attributes(
                span,
                {
                    "llm.token_count.prompt": usage.input_tokens,
                    "llm.token_count.completion": usage.output_tokens,
                },
            )
        return result.output.strip()


def _model_name(settings) -> str:
    return settings.vlm_chat_openai_compatible_model
