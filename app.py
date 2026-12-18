import os
import time
from pathlib import Path
from threading import Lock
from typing import Any

import streamlit as st
from dotenv import load_dotenv

import memory_core as core

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
CHAT_LOG_DIR = Path(os.getenv("MD_CHATBOT_LOG_DIR") or (APP_DIR / "conversations"))
CHAT_LOG_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title=core.CHATBOT_NAME,
    page_icon=":material/chat:",
    layout="centered",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def conversation_file_lock() -> Lock:
    return Lock()


def get_runtime(
    conversation: dict[str, Any], settings: dict[str, Any]
) -> dict[str, Any]:
    runtime_key = (conversation["id"], core.settings_key(settings))
    runtimes = st.session_state.runtimes
    runtime = runtimes.get(runtime_key)
    if runtime is None:
        llm = core.build_chat_model(settings)
        runtime = {
            "llm": llm,
            "memory": core.build_memory(settings, llm),
            "synced_count": 0,
        }
        runtimes[runtime_key] = runtime

    synced_count = runtime["synced_count"]
    runtime["synced_count"] += core.hydrate_memory(
        runtime["memory"], conversation["messages"][synced_count:]
    )
    return runtime


def show_memory_context(
    context: dict[str, Any], metrics: dict[str, Any] | None = None
) -> None:
    text = core.format_context_text(context)
    if text:
        est_tokens = core.estimate_tokens(text)
        caption_parts = [f"{len(text):,} chars", f"~{est_tokens:,} est. tokens"]
        if isinstance(metrics, dict):
            latency_ms = metrics.get("latency_ms")
            if isinstance(latency_ms, (int, float)):
                caption_parts.append(f"{latency_ms / 1000:.2f}s latency")
            usage = metrics.get("usage")
            if isinstance(usage, dict) and usage:
                token_bits = []
                if "input_tokens" in usage:
                    token_bits.append(f"{usage['input_tokens']:,} in")
                if "output_tokens" in usage:
                    token_bits.append(f"{usage['output_tokens']:,} out")
                if token_bits:
                    caption_parts.append("API tokens: " + " / ".join(token_bits))
        st.caption(" · ".join(caption_parts))
        st.code(text, language=None, wrap_lines=True, height=200)
    else:
        if isinstance(metrics, dict) and isinstance(metrics.get("latency_ms"), (int, float)):
            st.caption(
                f"No prior conversation memory in this context · "
                f"{metrics['latency_ms'] / 1000:.2f}s latency"
            )
        else:
            st.caption("There is no prior conversation memory in this context.")


def show_memory_preview(
    conversation: dict[str, Any], settings: dict[str, Any]
) -> None:
    chat_id = conversation["id"]
    panel = st.expander(
        "Compare memory types",
        icon=":material/compare_arrows:",
        key=f"preview_memory_{chat_id}",
        on_change="rerun",
    )
    if not panel.open:
        return

    with panel:
        st.caption(
            "Compare what each strategy would send using the same saved conversation."
        )
        left, right = st.columns(2)
        modes = list(core.MEMORY_DESCRIPTIONS)
        first = left.selectbox(
            "First memory type", modes, key=f"preview_first_{chat_id}"
        )
        second = right.selectbox(
            "Second memory type",
            [mode for mode in modes if mode != first],
            key=f"preview_second_{chat_id}",
        )

        preview_settings = []
        for column, mode in zip((left, right), (first, second)):
            with column:
                st.caption(core.MEMORY_DESCRIPTIONS[mode])
                options = {**settings, "mode": mode}
                if mode == "Window":
                    options["k"] = st.slider(
                        "Preview window size",
                        1,
                        10,
                        value=1,
                        key=f"preview_window_{chat_id}",
                    )
                elif mode == "Vector":
                    options["k"] = st.slider(
                        "Preview retrieval count",
                        1,
                        10,
                        value=1,
                        key=f"preview_vector_{chat_id}",
                    )
                elif mode == "Summary + buffer":
                    options["budget"] = st.slider(
                        "Preview token budget",
                        100,
                        2_000,
                        value=settings["budget"],
                        step=100,
                        key=f"preview_budget_{chat_id}",
                    )
                preview_settings.append(options)

        question = ""
        if "Vector" in (first, second):
            question = st.text_input(
                "Question for vector retrieval", key=f"preview_question_{chat_id}"
            ).strip()

        local_modes = {"Buffer", "Window"}
        provider_settings = [
            option for option in preview_settings if option["mode"] not in local_modes
        ]
        preview_key = (
            chat_id,
            conversation["updated_at"],
            question,
            tuple(core.settings_key(option) for option in provider_settings),
        )
        saved_key, saved_results = st.session_state.get("memory_preview", (None, {}))
        results = saved_results if saved_key == preview_key else {}
        if provider_settings:
            st.caption(
                f"Summary modes use your chat provider ({settings['provider']}). "
                f"Vector uses {settings['embed_provider']} embeddings."
            )
            if st.button(
                "Run preview",
                key=f"preview_run_{chat_id}",
                disabled="Vector" in (first, second) and not question,
            ):
                results = {}
                with st.spinner("Building memory preview…"):
                    for option in provider_settings:
                        mode = option["mode"]
                        try:
                            results[mode] = core.preview_memory(
                                conversation["messages"], option, question
                            )
                        except Exception as exc:
                            results[mode] = type(exc).__name__
                st.session_state.memory_preview = (preview_key, results)

        for column, option in zip((left, right), preview_settings):
            mode = option["mode"]
            with column:
                context = (
                    core.preview_memory(conversation["messages"], option, question)
                    if mode in local_modes
                    else results.get(mode)
                )
                if isinstance(context, dict):
                    show_memory_context(context)
                elif isinstance(context, str):
                    st.error(
                        f"{mode} preview failed ({context}). Check your provider settings."
                    )
                else:
                    st.caption("Run the preview to see this strategy’s context.")


def show_memory_snapshot(mode: str, snapshot: dict[str, Any]) -> None:
    parameters = snapshot.get("settings")
    details = f"Reply {snapshot['reply']}"
    if isinstance(parameters, dict):
        if mode == "Window" and "k" in parameters:
            details += f" · {parameters['k']}-turn window"
        elif mode == "Vector" and "k" in parameters:
            embed_name = parameters.get("embed_provider", "Cohere")
            details += f" · up to {parameters['k']} retrieved turns ({embed_name})"
        elif mode == "Summary + buffer" and "budget" in parameters:
            details += f" · {parameters['budget']}-token budget"
    st.caption(details)
    show_memory_context(snapshot["context"], snapshot.get("metrics"))


def show_memory_panel(conversation: dict[str, Any]) -> None:
    last_mode = conversation["last_settings"].get("mode")
    snapshots = conversation["memory_snapshots"]
    memory_context = conversation["memory_context"]
    with st.expander("Memory used for the last response", icon=":material/memory:"):
        last_reply, compare = st.tabs(["Last reply", "Compare modes"])
        with last_reply:
            if memory_context is None:
                st.caption("A memory snapshot will appear here after the next reply.")
            elif isinstance(last_mode, str) and last_mode in snapshots:
                show_memory_snapshot(last_mode, snapshots[last_mode])
            else:
                show_memory_context(memory_context)
        with compare:
            if len(snapshots) < 2:
                st.caption(
                    "Send a message under two different memory strategies to compare their saved context."
                )
                return
            st.caption(
                "Each preview shows the context used by that strategy on its most recent reply."
            )
            modes = sorted(snapshots, key=lambda name: name != last_mode)
            left, right = st.columns(2)
            with left:
                first = st.selectbox(
                    "First strategy", modes, key=f"compare_first_{conversation['id']}"
                )
                show_memory_snapshot(first, snapshots[first])
            with right:
                second = st.selectbox(
                    "Second strategy",
                    [name for name in modes if name != first],
                    key=f"compare_second_{conversation['id']}",
                )
                show_memory_snapshot(second, snapshots[second])


def clear_conversation_runtimes(conversation_id: str) -> None:
    st.session_state.runtimes = {
        key: runtime
        for key, runtime in st.session_state.runtimes.items()
        if key[0] != conversation_id
    }


def reset_active_runtime() -> None:
    active_id = st.session_state.active_conversation_id
    if active_id is None:
        return
    clear_conversation_runtimes(active_id)
    st.toast("Active chat memory will be rebuilt from its saved messages.")


def close_delete_dialog() -> None:
    st.session_state.pending_delete_id = None


def delete_conversation(conversation_id: str) -> None:
    if not core.delete_conversation_file(
        conversation_id, CHAT_LOG_DIR, conversation_file_lock()
    ):
        return

    clear_conversation_runtimes(conversation_id)
    st.session_state.pop("memory_preview", None)
    if st.session_state.active_conversation_id == conversation_id:
        st.session_state.active_conversation_id = None
    close_delete_dialog()
    st.session_state.conversation_deleted = True


@st.dialog("Delete conversation?", on_dismiss=close_delete_dialog)
def confirm_delete(conversation_id: str, title: str) -> None:
    st.text(title)
    st.write("This permanently removes the conversation and its saved messages.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        cancel = st.button("Cancel", key="cancel_delete", on_click=close_delete_dialog)
        confirmed = st.button(
            "Delete",
            type="primary",
            key="confirm_delete",
            on_click=delete_conversation,
            args=(conversation_id,),
        )
    if cancel or (confirmed and st.session_state.pending_delete_id is None):
        st.rerun()
    if confirmed:
        st.error("Could not delete the saved conversation. Please try again.")


def init_session_state() -> None:
    with conversation_file_lock():
        st.session_state.conversations = core.load_conversations(CHAT_LOG_DIR)

    if "active_conversation_id" not in st.session_state:
        recent = core.sort_conversations(st.session_state.conversations)
        st.session_state.active_conversation_id = recent[0]["id"] if recent else None

    st.session_state.setdefault("runtimes", {})
    st.session_state.setdefault("pending_delete_id", None)
    if st.session_state.pop("conversation_deleted", False):
        st.toast("Conversation deleted.")

    previous_chat_id = st.session_state.active_conversation_id
    if (
        previous_chat_id is not None
        and previous_chat_id not in st.session_state.conversations
    ):
        clear_conversation_runtimes(previous_chat_id)
        st.session_state.active_conversation_id = None

    st.session_state.setdefault("provider", "Gemini")
    st.session_state.setdefault("embed_provider", "Cohere")
    st.session_state.setdefault(
        "gemini_model", os.getenv("GEMINI_MODEL", core.DEFAULT_GEMINI_MODEL)
    )
    st.session_state.setdefault(
        "cohere_model", os.getenv("COHERE_MODEL", core.DEFAULT_COHERE_MODEL)
    )
    st.session_state.setdefault("memory_mode", "Buffer")
    st.session_state.setdefault("memory_k", 3)
    st.session_state.setdefault("token_budget", 500)


init_session_state()

with st.sidebar:
    st.header(core.CHATBOT_NAME, icon=":material/smart_toy:")
    if st.button(
        "New chat",
        icon=":material/edit_square:",
        type="primary",
        width="stretch",
        key="new_chat",
    ):
        st.session_state.active_conversation_id = None

    mode = st.selectbox(
        "Memory strategy", list(core.MEMORY_DESCRIPTIONS), key="memory_mode"
    )
    st.caption(core.MEMORY_DESCRIPTIONS[mode])
    k = st.session_state.memory_k
    budget = st.session_state.token_budget
    if mode in {"Window", "Vector"}:
        k = st.slider(
            "Window size in turns" if mode == "Window" else "Retrieved turns",
            1,
            10,
            key="memory_k",
            persist_state="session",
        )
    if mode == "Summary + buffer":
        budget = st.slider(
            "Token budget",
            100,
            2_000,
            step=100,
            key="token_budget",
            persist_state="session",
        )

    all_chats = core.sort_conversations(st.session_state.conversations)
    st.subheader("All conversations")
    if all_chats:
        search = st.text_input(
            "Search saved chats",
            type="search",
            placeholder="Search titles or messages",
            label_visibility="collapsed",
            key="chat_search",
        )
        matching_chats = core.filter_conversations(all_chats, search)
        if search.strip():
            st.caption(f"{len(matching_chats)} of {len(all_chats)} chats")
        for conversation in matching_chats:
            is_active = conversation["id"] == st.session_state.active_conversation_id
            if st.button(
                conversation["title"],
                icon=":material/chat_bubble:" if is_active else ":material/chat:",
                type="secondary",
                width="stretch",
                key=f"open_{conversation['id']}",
            ):
                st.session_state.active_conversation_id = conversation["id"]
    else:
        st.caption("Your conversations will appear here.")

    sidebar_active = (
        st.session_state.conversations.get(st.session_state.active_conversation_id)
        if st.session_state.active_conversation_id is not None
        else None
    )
    if sidebar_active is not None:
        with st.popover(
            "Rename conversation",
            icon=":material/edit:",
            width="stretch",
            key="rename_popover",
        ):
            with st.form(f"rename_form_{sidebar_active['id']}", clear_on_submit=False):
                new_title = st.text_input(
                    "Conversation title",
                    value=sidebar_active["title"],
                    max_chars=80,
                )
                if st.form_submit_button("Save title", type="primary", width="stretch"):
                    try:
                        renamed = core.rename_conversation(
                            sidebar_active,
                            new_title,
                            CHAT_LOG_DIR,
                            conversation_file_lock(),
                        )
                    except OSError:
                        st.error("Could not rename the conversation.")
                    else:
                        st.session_state.conversations[renamed["id"]] = renamed
                        st.toast("Conversation renamed.")
                        st.rerun()

        with st.popover(
            "Export conversation",
            icon=":material/download:",
            width="stretch",
            key="export_popover",
        ):
            st.download_button(
                "Download Markdown",
                data=core.export_conversation_markdown(sidebar_active),
                file_name=f"{sidebar_active['id']}.md",
                mime="text/markdown",
                icon=":material/description:",
                width="stretch",
                key=f"export_md_{sidebar_active['id']}",
            )
            st.download_button(
                "Download JSON",
                data=core.export_conversation_json(sidebar_active),
                file_name=f"{sidebar_active['id']}.json",
                mime="application/json",
                icon=":material/data_object:",
                width="stretch",
                key=f"export_json_{sidebar_active['id']}",
            )

        if st.button(
            "Delete conversation",
            icon=":material/delete:",
            width="stretch",
            key="delete_conversation",
        ):
            st.session_state.pending_delete_id = sidebar_active["id"]

    st.space("small")
    with st.expander("AI and memory settings", icon=":material/tune:"):
        provider = st.selectbox(
            "Chat provider", ["Gemini", "Cohere"], key="provider"
        )
        if provider == "Gemini":
            model = st.text_input("Model ID", key="gemini_model")
        else:
            model = st.text_input("Model ID", key="cohere_model")

        embed_provider = st.selectbox(
            "Vector embedding provider",
            ["Cohere", "Gemini"],
            key="embed_provider",
            help="Used when Memory strategy is set to Vector.",
        )

        key_status = core.api_key_status()
        gemini_state = "Configured" if key_status["Gemini"] else "Missing"
        cohere_state = "Configured" if key_status["Cohere"] else "Missing"
        st.caption(f"API keys · Gemini: {gemini_state} · Cohere: {cohere_state}")

        st.button(
            "Rebuild active memory",
            icon=":material/refresh:",
            width="stretch",
            disabled=st.session_state.active_conversation_id is None,
            on_click=reset_active_runtime,
            key="reset_memory",
        )

    st.caption("Chats are saved locally in the conversations folder.")


pending_id = st.session_state.pending_delete_id
if pending_id is not None:
    pending_conversation = st.session_state.conversations.get(pending_id)
    if pending_conversation is None:
        close_delete_dialog()
    else:
        confirm_delete(pending_id, pending_conversation["title"])


settings = {
    "provider": provider,
    "model": model.strip(),
    "mode": mode,
    "k": k,
    "budget": budget,
    "embed_provider": embed_provider,
}

active_id = st.session_state.active_conversation_id
active_conversation = (
    st.session_state.conversations.get(active_id) if active_id is not None else None
)
messages = active_conversation["messages"] if active_conversation else []

if active_conversation is not None:
    st.subheader(active_conversation["title"], icon=":material/chat_bubble:")
    last_mode = active_conversation["last_settings"].get("mode")
    mode_label = f"Next reply uses **{mode}**"
    if isinstance(last_mode, str) and last_mode in core.MEMORY_DESCRIPTIONS:
        mode_label += f" · Last reply used **{last_mode}**"
    st.caption(mode_label)
    show_memory_preview(active_conversation, settings)
    show_memory_panel(active_conversation)
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
else:
    with st.container(horizontal_alignment="center"):
        st.title("How can I help?", icon=":material/auto_awesome:")
        st.caption(
            "Start a conversation. Each new chat will be saved and shown in the sidebar."
        )

suggestions = {
    ":blue[:material/lightbulb:] Explain a concept": "Explain a useful concept in simple terms.",
    ":green[:material/code:] Help me code": "Help me write and understand a small Python program.",
    ":violet[:material/edit_note:] Improve my writing": "Help me improve a piece of writing.",
}

retry_prompt: str | None = None
if active_conversation is not None and core.has_pending_user_message(messages):
    st.warning(
        "The last user message did not receive a reply.",
        title="Pending reply",
    )
    if st.button(
        "Retry last message",
        icon=":material/replay:",
        key=f"retry_{active_conversation['id']}",
    ):
        retry_prompt = messages[-1]["content"]

prompt = st.chat_input(
    f"Message {core.CHATBOT_NAME}",
    key=f"chat_prompt_{active_id or 'new'}",
    submit_mode="disable",
)

if not messages:
    suggestion_slot = st.empty()
    selected_suggestion = suggestion_slot.pills(
        "Try asking",
        list(suggestions),
        label_visibility="collapsed",
        key=f"suggestions_{active_id or 'new'}",
    )
    if selected_suggestion:
        prompt = suggestions[selected_suggestion]
    if prompt:
        suggestion_slot.empty()

active_prompt = retry_prompt or prompt

if active_prompt:
    if not settings["model"]:
        st.error("Enter a model ID in AI and memory settings.")
        st.stop()

    new_chat = active_conversation is None
    if active_conversation is None:
        active_conversation = core.create_conversation(active_prompt)

    reuse_pending_user = retry_prompt is not None or (
        core.has_pending_user_message(active_conversation["messages"])
        and active_conversation["messages"][-1]["content"] == active_prompt
    )
    if not reuse_pending_user:
        try:
            active_conversation = core.append_message(
                active_conversation,
                "user",
                active_prompt,
                CHAT_LOG_DIR,
                conversation_file_lock(),
                new=new_chat,
            )
        except OSError:
            st.error(
                "Could not save your message. Check that the conversation is still available."
            )
            st.stop()
        st.session_state.conversations[active_conversation["id"]] = active_conversation
        st.session_state.active_conversation_id = active_conversation["id"]
        with st.chat_message("user"):
            st.markdown(active_prompt)

    try:
        runtime = get_runtime(active_conversation, settings)
        inputs = {"input": active_prompt}
        context = runtime["memory"].load_memory_variables(inputs)
        chat_prompt = core.build_chat_prompt(core.CHATBOT_NAME)

        with st.chat_message("assistant"):
            started = time.perf_counter()
            with st.status(":shimmer[Thinking]", type="compact") as status:
                response = (chat_prompt | runtime["llm"]).invoke(
                    {
                        "context": str(context),
                        "question": active_prompt,
                    }
                )
                elapsed_s = time.perf_counter() - started
                status.update(
                    label=f"Response ready ({elapsed_s:.2f}s)", state="complete"
                )
            answer = core.extract_text(response)
            st.markdown(answer)

        runtime["memory"].save_context(inputs, {"output": answer})
    except Exception as exc:
        st.session_state.runtimes.pop(
            (active_conversation["id"], core.settings_key(settings)), None
        )
        st.error(
            f"{type(exc).__name__}: {exc}", title="Could not generate a response"
        )
        st.caption(
            "Check the API key, model ID, provider availability, and memory-mode "
            "requirements. Your message is still saved in this chat."
        )
    else:
        context_text = core.format_context_text(context)
        usage_metrics = core.extract_usage_metrics(response)
        snapshot_metrics: dict[str, Any] = {
            "context_chars": len(context_text),
            "est_context_tokens": core.estimate_tokens(context_text),
            "latency_ms": round(elapsed_s * 1000),
        }
        if usage_metrics:
            snapshot_metrics["usage"] = usage_metrics

        reply_number = 1 + sum(
            message["role"] == "assistant"
            for message in active_conversation["messages"]
        )
        reply_conversation = {
            **active_conversation,
            "last_settings": settings,
            "memory_context": context,
            "memory_snapshots": {
                **active_conversation["memory_snapshots"],
                mode: {
                    "context": context,
                    "settings": settings,
                    "reply": reply_number,
                    "metrics": snapshot_metrics,
                },
            },
        }
        try:
            saved_conversation = core.append_message(
                reply_conversation,
                "assistant",
                answer,
                CHAT_LOG_DIR,
                conversation_file_lock(),
            )
        except OSError:
            clear_conversation_runtimes(active_conversation["id"])
            st.error(
                "Could not save the reply. Check that the conversation is still available."
            )
        else:
            runtime["synced_count"] = len(saved_conversation["messages"])
            st.rerun()
