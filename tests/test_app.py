import json
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Lock
from typing import Any
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import memory_core as core  # noqa: E402


class FakeChatModel(BaseChatModel):
    """Deterministic chat model for testing memory strategies and UI turns."""

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        joined = "\n".join(str(msg.content) for msg in messages)
        if "Progressively summarize" in joined or "Current summary" in joined:
            text = "Summary: The science fair project is Solar Sprout with a budget of INR 1,500."
        elif "Solar Sprout" in joined:
            text = "Your science fair project is called Solar Sprout."
        else:
            text = "I do not remember that detail from the supplied context."
        ai_msg = AIMessage(
            content=text,
            usage_metadata={"input_tokens": 24, "output_tokens": 10, "total_tokens": 34},
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def get_num_tokens_from_messages(self, messages: list[BaseMessage]) -> int:
        return sum(max(1, len(str(msg.content)) // 4) for msg in messages)


class FakeEmbeddings(Embeddings):
    """Deterministic keyword-based embeddings for VectorStoreRetrieverMemory tests."""

    KEYWORDS = ("solar", "sprout", "budget", "sensor", "poster", "project")

    def _embed(self, text: str) -> list[float]:
        lowered = text.casefold()
        vec = [float(lowered.count(word)) for word in self.KEYWORDS]
        if not any(vec):
            vec[0] = 0.01
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


SOLAR_SPROUT_HISTORY = [
    {
        "role": "user",
        "content": "Remember that our science fair project is called Solar Sprout.",
        "timestamp": "2026-12-01T00:00:01+00:00",
    },
    {
        "role": "assistant",
        "content": "Got it, your science fair project is called Solar Sprout.",
        "timestamp": "2026-12-01T00:00:02+00:00",
    },
    {
        "role": "user",
        "content": "Our budget is INR 1,500. Suggest a budget split.",
        "timestamp": "2026-12-01T00:00:03+00:00",
    },
    {
        "role": "assistant",
        "content": "Allocate INR 700 for sensors, INR 500 for panels, INR 300 for the board.",
        "timestamp": "2026-12-01T00:00:04+00:00",
    },
    {
        "role": "user",
        "content": "Give me three ideas for a poster layout.",
        "timestamp": "2026-12-01T00:00:05+00:00",
    },
    {
        "role": "assistant",
        "content": "Use a three-column grid, problem-solution flow, or visual timeline.",
        "timestamp": "2026-12-01T00:00:06+00:00",
    },
]


class MemoryCoreTests(unittest.TestCase):
    def test_five_memory_strategies_behave_distinctly(self) -> None:
        base_settings = {
            "provider": "Gemini",
            "model": "fake-model",
            "k": 1,
            "budget": 60,
            "embed_provider": "Cohere",
        }
        question = "What did we name our science fair project?"

        with (
            patch("memory_core.build_chat_model", return_value=FakeChatModel()),
            patch("memory_core.build_embeddings", return_value=FakeEmbeddings()),
        ):
            buffer_ctx = core.preview_memory(
                SOLAR_SPROUT_HISTORY, {**base_settings, "mode": "Buffer"}, question
            )
            window_ctx = core.preview_memory(
                SOLAR_SPROUT_HISTORY, {**base_settings, "mode": "Window"}, question
            )
            summary_ctx = core.preview_memory(
                SOLAR_SPROUT_HISTORY, {**base_settings, "mode": "Summary"}, question
            )
            hybrid_ctx = core.preview_memory(
                SOLAR_SPROUT_HISTORY,
                {**base_settings, "mode": "Summary + buffer"},
                question,
            )
            vector_ctx = core.preview_memory(
                SOLAR_SPROUT_HISTORY, {**base_settings, "mode": "Vector"}, question
            )

        self.assertIn("Solar Sprout", buffer_ctx["history"])
        self.assertIn("poster layout", buffer_ctx["history"])

        self.assertNotIn("Solar Sprout", window_ctx["history"])
        self.assertIn("poster layout", window_ctx["history"])

        self.assertIn("Summary:", summary_ctx["history"])
        self.assertIn("Solar Sprout", summary_ctx["history"])

        self.assertIn("Solar Sprout", hybrid_ctx["history"])
        self.assertIn("poster layout", hybrid_ctx["history"])

        self.assertIn("Solar Sprout", vector_ctx["relevant"])
        self.assertNotIn("poster layout", vector_ctx["relevant"])

    def test_mode_switch_hydration_replays_missing_turns(self) -> None:
        buffer_mem = core.build_memory(
            {"mode": "Buffer", "k": 3, "budget": 500, "embed_provider": "Cohere"}
        )
        synced = core.hydrate_memory(buffer_mem, SOLAR_SPROUT_HISTORY[:2])
        self.assertEqual(synced, 2)

        # Simulate adding a turn under Window, then hydrating the earlier Buffer instance.
        synced += core.hydrate_memory(buffer_mem, SOLAR_SPROUT_HISTORY[2:4])
        self.assertEqual(synced, 4)
        ctx = buffer_mem.load_memory_variables({"input": "budget?"})
        self.assertIn("Solar Sprout", ctx["history"])
        self.assertIn("INR 1,500", ctx["history"])

    def test_persistence_search_rename_export_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chat_dir = Path(tmp)
            lock = Lock()

            chat = core.create_conversation("Remember Solar Sprout")
            chat = core.append_message(
                chat, "user", "Remember Solar Sprout", chat_dir, lock, new=True
            )
            chat = core.append_message(
                chat, "assistant", "Saved Solar Sprout.", chat_dir, lock
            )

            # Corrupt file should be ignored cleanly.
            (chat_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
            # Legacy list-only log should load cleanly.
            (chat_dir / "conversation_2026-11-28.json").write_text(
                json.dumps([{"role": "user", "content": "legacy hi", "timestamp": "t1"}]),
                encoding="utf-8",
            )

            loaded = core.load_conversations(chat_dir)
            self.assertIn(chat["id"], loaded)
            self.assertIn("conversation_2026-11-28", loaded)
            self.assertNotIn("broken", loaded)

            matches = core.filter_conversations(
                core.sort_conversations(loaded), "solar sprout"
            )
            self.assertEqual([c["id"] for c in matches], [chat["id"]])

            renamed = core.rename_conversation(chat, "Science Fair Notes", chat_dir, lock)
            self.assertEqual(renamed["title"], "Science Fair Notes")
            self.assertIn("# Science Fair Notes", core.export_conversation_markdown(renamed))
            self.assertIn(chat["id"], core.export_conversation_json(renamed))

            self.assertTrue(core.delete_conversation_file(chat["id"], chat_dir, lock))
            self.assertNotIn(chat["id"], core.load_conversations(chat_dir))


class StreamlitAppUITests(unittest.TestCase):
    def test_chat_turn_rename_retry_and_delete_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.dict("os.environ", {"MD_CHATBOT_LOG_DIR": tmp}),
                patch("memory_core.build_chat_model", return_value=FakeChatModel()),
                patch("memory_core.build_embeddings", return_value=FakeEmbeddings()),
            ):
                at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=15)
                at.run()
                self.assertFalse(at.exception)
                self.assertIsNone(at.session_state["active_conversation_id"])

                # Send a first turn with the fake LLM.
                at.chat_input[0].set_value(
                    "Remember that our science fair project is called Solar Sprout."
                ).run()
                self.assertFalse(at.exception)

                active_id = at.session_state["active_conversation_id"]
                self.assertIsNotNone(active_id)
                convo = at.session_state["conversations"][active_id]
                self.assertEqual(len(convo["messages"]), 2)
                self.assertIn("Buffer", convo["memory_snapshots"])
                self.assertIn("metrics", convo["memory_snapshots"]["Buffer"])
                self.assertGreaterEqual(
                    convo["memory_snapshots"]["Buffer"]["metrics"]["latency_ms"], 0
                )

                # Simulate an unanswered trailing user prompt and verify the Retry button appears and works.
                pending_chat = core.create_conversation("Pending test")
                pending_chat = core.append_message(
                    pending_chat,
                    "user",
                    "What is Solar Sprout?",
                    Path(tmp),
                    Lock(),
                    new=True,
                )
                at.session_state["active_conversation_id"] = pending_chat["id"]
                at.run()
                self.assertFalse(at.exception)
                at.button(key=f"retry_{pending_chat['id']}").click().run()
                self.assertFalse(at.exception)
                retried = at.session_state["conversations"][pending_chat["id"]]
                self.assertEqual(len(retried["messages"]), 2)
                self.assertEqual(retried["messages"][0]["role"], "user")
                self.assertEqual(retried["messages"][1]["role"], "assistant")

                # Open delete dialog and confirm deletion.
                at.button(key="delete_conversation").click().run()
                self.assertFalse(at.exception)
                at.button(key="confirm_delete").click().run()
                self.assertFalse(at.exception)
                self.assertNotIn(pending_chat["id"], at.session_state["conversations"])


if __name__ == "__main__":
    unittest.main()
