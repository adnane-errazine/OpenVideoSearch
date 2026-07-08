"""Scenario C/D — native replay: durable rows → valid native message list.

replay_native is the keystone of cross-run prompt-cache reuse: run N+1's prefix is the
deterministic replay of prior rows, so it extends run N's array. These tests assert the
reconstruction is deterministic and never orphans a tool_use/tool_result pair — including
the searcher delegation (agent_call/agent_result), whose ids are synthesized from the
shared child_run_id.
"""

from api.db.models import MessageRecord
from api.services.agent.context_builder import replay_native

from .scripted import assert_valid_pairing


def _rows() -> list[MessageRecord]:
    """A realistic root-run transcript: a tool turn + a searcher delegation + final answer."""
    return [
        MessageRecord(thread_id="t", run_id="r1", sequence_number=1, role="user", content="Q1"),
        MessageRecord(
            thread_id="t",
            run_id="r1",
            sequence_number=2,
            role="assistant_tool_call",
            content="",
            record_metadata={
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "get_media_info", "arguments": "{}"},
                    }
                ]
            },
        ),
        MessageRecord(
            thread_id="t",
            run_id="r1",
            sequence_number=3,
            role="tool_result",
            tool_name="get_media_info",
            tool_call_id="call_a",
            content="media info body",
        ),
        MessageRecord(
            thread_id="t",
            run_id="r1",
            sequence_number=4,
            role="agent_call",
            tool_name="run_searcher_subagent",
            content="search task",
            child_run_id="child_1",
        ),
        MessageRecord(
            thread_id="t",
            run_id="r1",
            sequence_number=5,
            role="agent_result",
            tool_name="run_searcher_subagent",
            content="handoff note",
            child_run_id="child_1",
        ),
        MessageRecord(
            thread_id="t", run_id="r1", sequence_number=6, role="assistant", content="Answer 1"
        ),
    ]


class TestReplayNative:
    def test_pairing_is_valid(self):
        native = replay_native(_rows())
        assert_valid_pairing(native)

    def test_delegation_pair_uses_shared_child_run_id(self):
        native = replay_native(_rows())
        # The agent_call → assistant(tool_calls) and agent_result → tool share one id.
        assistant_searcher = next(
            m
            for m in native
            if m["role"] == "assistant"
            and (m.get("tool_calls") or [{}])[0].get("function", {}).get("name")
            == "run_searcher_subagent"
        )
        searcher_id = assistant_searcher["tool_calls"][0]["id"]
        tool_results = [m for m in native if m["role"] == "tool"]
        assert any(m["tool_call_id"] == searcher_id for m in tool_results)
        assert searcher_id == "call_child_1"

    def test_compacted_tool_result_replays_as_preview(self):
        # The result needs its paired assistant call — replay drops unpaired tool rows.
        rows = [
            MessageRecord(
                thread_id="t",
                run_id="r1",
                sequence_number=1,
                role="assistant_tool_call",
                content="",
                record_metadata={
                    "tool_calls": [
                        {
                            "id": "call_a",
                            "type": "function",
                            "function": {"name": "read_span", "arguments": "{}"},
                        }
                    ]
                },
            ),
            MessageRecord(
                thread_id="t",
                run_id="r1",
                sequence_number=2,
                role="tool_result",
                tool_call_id="call_a",
                content="ORIGINAL FULL BODY",
                compacted_to_asset_id="asset_1",
                compaction_preview="short preview",
            ),
        ]
        native = replay_native(rows)
        assert native[1]["content"] == "short preview"
        assert "ORIGINAL FULL BODY" not in native[1]["content"]

    def test_cross_run_prefix_is_deterministic(self):
        """Run N+1's replayed prefix == run N's replayed array (the cacheable prefix)."""
        rows_run1 = _rows()
        s1 = replay_native(rows_run1)
        # Run 2 appends a new turn; its prior-rows replay must reproduce s1 exactly.
        rows_run2 = [*rows_run1]  # same persisted rows are read again next run
        s2_prefix = replay_native(rows_run2)
        assert s2_prefix == s1

    def test_prior_user_image_replays_as_image_block(self):
        """A prior turn's attached image is re-injected as a user-role image_url block."""
        row = MessageRecord(
            id="msg_img",
            thread_id="t",
            run_id="r1",
            sequence_number=1,
            role="user",
            content="what is in this image?",
            asset_ids=["att_1"],
        )
        block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        # Without the map: text-only (image dropped).
        assert replay_native([row])[0]["content"] == "what is in this image?"
        # With the map: text + image block, in order.
        native = replay_native([row], {"msg_img": [block]})
        content = native[0]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "what is in this image?"}
        assert content[1] == block


_IMG = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZZZ"}}


def _tool_call_msg(call_ids: list[str]) -> MessageRecord:
    return MessageRecord(
        thread_id="t",
        run_id="r1",
        sequence_number=2,
        role="assistant_tool_call",
        content="",
        record_metadata={
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "zoom_clip", "arguments": "{}"},
                }
                for cid in call_ids
            ]
        },
    )


class TestToolImageRehydration:
    def test_tool_image_replays_as_trailing_user_message(self):
        rows = [
            _tool_call_msg(["call_a"]),
            MessageRecord(
                id="tr1",
                thread_id="t",
                run_id="r1",
                sequence_number=3,
                role="tool_result",
                tool_name="zoom_clip",
                tool_call_id="call_a",
                content="[2 image(s)]",
            ),
            MessageRecord(
                thread_id="t", run_id="r1", sequence_number=4, role="assistant", content="Answer"
            ),
        ]
        native = replay_native(rows, None, {"tr1": [_IMG, _IMG]})
        assert_valid_pairing(native)
        # tool message keeps its text; a user image message is inserted AFTER it, BEFORE the answer.
        roles = [m["role"] for m in native]
        assert roles == ["assistant", "tool", "user", "assistant"]
        assert native[2]["content"][1] == _IMG and native[2]["content"][2] == _IMG

    def test_compacted_tool_result_skips_images(self):
        rows = [
            _tool_call_msg(["call_a"]),
            MessageRecord(
                id="tr1",
                thread_id="t",
                run_id="r1",
                sequence_number=3,
                role="tool_result",
                tool_call_id="call_a",
                content="full",
                compacted_to_asset_id="a1",
                compaction_preview="preview",
            ),
            MessageRecord(
                thread_id="t", run_id="r1", sequence_number=4, role="assistant", content="A"
            ),
        ]
        # Even if blocks are offered, a compacted (unloaded) row must not rehydrate them.
        native = replay_native(rows, None, {"tr1": [_IMG]})
        assert [m["role"] for m in native] == ["assistant", "tool", "assistant"]
        assert native[1]["content"] == "preview"

    def test_parallel_batch_buffers_into_one_user_message(self):
        rows = [
            _tool_call_msg(["call_a", "call_b"]),
            MessageRecord(
                id="tr1",
                thread_id="t",
                run_id="r1",
                sequence_number=3,
                role="tool_result",
                tool_call_id="call_a",
                content="[1 image]",
            ),
            MessageRecord(
                id="tr2",
                thread_id="t",
                run_id="r1",
                sequence_number=4,
                role="tool_result",
                tool_call_id="call_b",
                content="[1 image]",
            ),
            MessageRecord(
                thread_id="t", run_id="r1", sequence_number=5, role="assistant", content="A"
            ),
        ]
        native = replay_native(rows, None, {"tr1": [_IMG], "tr2": [_IMG]})
        assert_valid_pairing(native)
        # Both tool replies precede a single user image message (pairing intact).
        assert [m["role"] for m in native] == ["assistant", "tool", "tool", "user", "assistant"]
        images = [b for b in native[3]["content"] if b.get("type") == "image_url"]
        assert len(images) == 2


class TestUnpairedToolCalls:
    """scout_corpus persists no tool_result row (pointers-only by design), so replay must
    strip its dangling tool_calls entry — strict endpoints (Anthropic OpenAI-compat) 400
    on any assistant tool_call without a paired reply, wedging the thread permanently."""

    def _scouted_rows(self) -> list[MessageRecord]:
        return [
            MessageRecord(thread_id="t", run_id="r1", sequence_number=1, role="user", content="Q"),
            MessageRecord(
                thread_id="t",
                run_id="r1",
                sequence_number=2,
                role="assistant_tool_call",
                content="",
                record_metadata={
                    "tool_calls": [
                        {
                            "id": "call_scout",
                            "type": "function",
                            "function": {"name": "scout_corpus", "arguments": "{}"},
                        },
                        {
                            "id": "call_search",
                            "type": "function",
                            "function": {"name": "hybrid_search", "arguments": "{}"},
                        },
                    ]
                },
            ),
            MessageRecord(
                thread_id="t",
                run_id="r1",
                sequence_number=3,
                role="tool_result",
                tool_name="hybrid_search",
                tool_call_id="call_search",
                content="results",
            ),
            MessageRecord(
                thread_id="t", run_id="r1", sequence_number=4, role="assistant", content="A"
            ),
        ]

    def test_dangling_call_is_stripped_and_pairing_valid(self):
        out = replay_native(self._scouted_rows())
        assert_valid_pairing(out)
        all_ids = [tc["id"] for m in out for tc in (m.get("tool_calls") or [])]
        assert "call_scout" not in all_ids
        assert "call_search" in all_ids

    def test_scout_only_turn_drops_empty_assistant_message(self):
        rows = self._scouted_rows()
        rows[1].record_metadata = {
            "tool_calls": [
                {
                    "id": "call_scout",
                    "type": "function",
                    "function": {"name": "scout_corpus", "arguments": "{}"},
                }
            ]
        }
        out = replay_native([rows[0], rows[1], rows[3]])
        assert_valid_pairing(out)
        assert all(not m.get("tool_calls") for m in out)
        assert [m["role"] for m in out] == ["user", "assistant"]
