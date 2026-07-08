"""Unit tests for mid-run compaction primitives + the rebased budget (no DB, no model calls)."""

from api.services.agent.context_builder import strip_reasoning
from api.services.agent.token_budget import TokenCounter
from openvideosearch_core.config import Settings


class TestStripReasoning:
    def test_drops_reasoning_keeps_structure(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "assistant", "content": "a", "reasoning": "cot", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "r"},
        ]
        out = strip_reasoning(msgs)
        assert "reasoning" not in out[1]
        assert out[1]["content"] == "a" and out[1]["tool_calls"] == [{"id": "1"}]
        assert out[2] == msgs[2]  # non-assistant untouched

    def test_does_not_mutate_input(self):
        msgs = [{"role": "assistant", "content": "a", "reasoning": "cot"}]
        strip_reasoning(msgs)
        assert "reasoning" in msgs[0]


class TestCountNativeMessages:
    def test_counts_content_reasoning_and_tool_calls(self):
        c = TokenCounter(Settings())
        msgs = [{"role": "assistant", "content": "hello world", "reasoning": "think hard"}]
        assert c.count_native_messages(msgs) == c.count_text("hello world") + c.count_text(
            "think hard"
        )

    def test_images_count_as_estimate_not_base64(self):
        c = TokenCounter(Settings(agent_image_token_estimate=1536))
        big = "data:image/png;base64," + "A" * 100_000
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": big}},
                ],
            }
        ]
        # The estimate, not the ~25k tokens the base64 would tokenize to.
        assert c.count_native_messages(msgs) == c.count_text("look") + 1536


class TestInputCeiling:
    def test_usable_budget_is_window_minus_two_reserve(self):
        c = TokenCounter(Settings(agent_context_window_tokens=131_072, agent_reserve_tokens=20_000))
        assert c.usable_input_budget() == 131_072 - 40_000
        assert c.usable_input_budget(system_overhead=5_000) == 131_072 - 40_000 - 5_000


class TestUnloadPriorImages:
    """The searcher's image-shed: drop oldest zoom frames first, keep the freshest round."""

    @staticmethod
    def _img():
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QQ=="}}

    @classmethod
    def _count_images(cls, messages):
        return sum(
            1
            for m in messages
            if isinstance(m.get("content"), list)
            for b in m["content"]
            if isinstance(b, dict) and b.get("type") == "image_url"
        )

    def test_sheds_oldest_until_need_met_and_protects_fresh(self):
        from api.services.agent.agent_executor import AgentExecutor

        messages = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "user", "content": [{"type": "text", "text": "R1"}, self._img(), self._img()]},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2"}]},
            {"role": "user", "content": [{"type": "text", "text": "R2"}, self._img()]},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "3"}]},  # last assistant → 6
            {"role": "user", "content": [{"type": "text", "text": "R3"}, self._img(), self._img()]},
        ]
        # Free 2 images (2 × 1536); only the two oldest (round 1) should go.
        out = AgentExecutor._unload_prior_images(messages, 1536, 3072, protect_from=6)
        assert self._count_images(out) == 3  # 5 → shed 2
        assert self._count_images([out[7]]) == 2  # freshest round untouched
        assert self._count_images([out[5]]) == 1  # round 2 untouched once the need was met
        assert any("re-fetch its asset" in str(b) for b in out[3]["content"])  # breadcrumb in place

    def test_protects_freshest_even_when_need_is_huge(self):
        from api.services.agent.agent_executor import AgentExecutor

        messages = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "user", "content": [self._img(), self._img()]},  # older
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2"}]},  # protect_from = 2
            {"role": "user", "content": [self._img()]},  # freshest — must survive
        ]
        out = AgentExecutor._unload_prior_images(messages, 1536, 999_999, protect_from=2)
        assert self._count_images([out[3]]) == 1  # freshest never shed
        assert self._count_images([out[1]]) == 0  # everything older shed

    def test_no_op_when_nothing_to_free(self):
        from api.services.agent.agent_executor import AgentExecutor

        messages = [{"role": "user", "content": [self._img()]}]
        assert AgentExecutor._unload_prior_images(messages, 1536, 0, protect_from=1) is messages


class _IntCounter:
    """Each 'message' IS its integer token count — isolates the token-split arithmetic."""

    def count_message(self, m):
        return m


class TestTokenSplit:
    """The token-budgeted shed: kept region bounded by tokens, not a message count, with a
    min-keep floor for continuity — so one oversized message can't keep it near the trigger."""

    def _svc(self):
        from api.services.agent.compaction import CompactionService

        svc = CompactionService(repo=None, settings=Settings())  # type: ignore[arg-type]
        svc._tokens = _IntCounter()  # type: ignore[assignment]
        return svc

    def test_kept_region_stays_within_token_budget(self):
        svc = self._svc()
        window = [50] * 20  # light messages
        split = svc._token_split(window, budget_tokens=500, min_keep=2)
        kept = window[split:]
        assert sum(kept) <= 500
        assert len(kept) == 10  # keeps as many recent as fit (500/50), not just min_keep

    def test_floor_holds_when_recent_is_heavy(self):
        svc = self._svc()
        window = [1000] * 20  # each message alone busts a 500 budget
        split = svc._token_split(window, budget_tokens=500, min_keep=3)
        assert len(window[split:]) == 3  # token budget would keep <3; the floor wins

    def test_sheds_old_heavy_message(self):
        svc = self._svc()
        window = [5000] + [50] * 19  # one huge OLD message at index 0
        split = svc._token_split(window, budget_tokens=400, min_keep=2)
        assert split > 0  # the heavy message is summarized, not kept
        assert sum(window[split:]) <= 400
