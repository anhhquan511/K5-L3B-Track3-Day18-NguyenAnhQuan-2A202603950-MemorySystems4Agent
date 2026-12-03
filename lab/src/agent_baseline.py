from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text

_RECALL_FIELD_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", ("tên", "là ai", "bạn biết", "name", "who am i")),
    ("location", ("ở đâu", "nơi ở", "sống ở", "đang sống", "sinh sống", "đang ở", "còn ở", "chỗ ở", "location", "live")),
    ("profession", ("nghề", "làm gì", "công việc", "profession", "job")),
    ("response_style", ("style", "kiểu trả lời", "phong cách", "cách trả lời", "trả lời như thế nào")),
    ("interests", ("quan tâm", "sở thích", "chủ đề", "interest", "hobby")),
    ("favorite_drink", ("đồ uống", "uống gì", "thức uống", "drink")),
    ("favorite_food", ("món ăn", "ăn gì", "food")),
    ("pet", ("nuôi con gì", "thú cưng", "con gì", "pet")),
)

_RECALL_INTENT_CUES = (
    "?",
    "nhắc lại",
    "nhớ lại",
    "tóm tắt",
    "mô tả ngắn gọn",
    "là gì",
    "ở đâu",
    "tên gì",
    "nghề gì",
    "con gì",
    "như thế nào",
    "đâu mới là",
    "có biết",
    "có sống ở",
    "có còn ở",
)


def _detect_requested_fields(message: str) -> list[str]:
    folded = normalize_text(message).casefold()
    if not any(cue in folded for cue in _RECALL_INTENT_CUES):
        return []
    requested: list[str] = []
    for key, cues in _RECALL_FIELD_CUES:
        if any(cue in folded for cue in cues):
            requested.append(key)
    if not requested and any(cue in folded for cue in ("tóm tắt", "mô tả ngắn gọn", "những gì đã nhớ")):
        return list(PROFILE_FIELDS.keys())
    return requested


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (Baseline): chỉ có bộ nhớ trong cùng một thread, không lưu hồ sơ bền vững."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Xử lý một lượt hội thoại cho `thread_id`; trả về dict có key `response`."""

        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline không có compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline không tạo hay đọc file hồ sơ bền vững.
        return 0

    def _session_facts(self, messages: list[dict[str, str]]) -> dict[str, str]:
        """Chỉ tổng hợp thông tin tạm thời từ lịch sử của đúng thread hiện tại."""

        facts: dict[str, str] = {}
        for item in messages:
            if item.get("role") != "user":
                continue
            updates = extract_profile_updates(item.get("content", ""))
            facts.update(updates)
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline xử lý toàn bộ lịch sử trong thread ở mỗi lượt (không compact).
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)

        requested = _detect_requested_fields(message)
        if requested:
            facts = self._session_facts(session.messages)
            lines = [
                f"- {PROFILE_FIELDS[key]}: {facts[key]}"
                for key in requested
                if key in facts
            ]
            if lines:
                answer = "\n".join(lines)
            else:
                answer = "Mình chưa có thông tin đó trong phiên hiện tại."
        else:
            answer = "Đã ghi nhận trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": answer})

        turn_tokens = estimate_tokens(message) + estimate_tokens(answer)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": answer,
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Đường chạy live tùy chọn (bonus) khi bật LLM_PROVIDER có credentials."""

        from model_provider import input_tokens_from_usage, message_text, turn_messages

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        result = self.langchain_agent.invoke(
            {"messages": [("user", message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        all_msgs = result.get("messages", [])
        latest = turn_messages(all_msgs)
        answer = message_text(all_msgs[-1]) if all_msgs else ""
        usage_prompt = input_tokens_from_usage(latest)
        prompt_tokens = (
            usage_prompt
            if usage_prompt is not None
            else sum(estimate_tokens(item["content"]) for item in session.messages)
        )

        session.messages.append({"role": "assistant", "content": answer})
        turn_tokens = estimate_tokens(message) + estimate_tokens(answer)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens
        return {
            "response": answer,
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Khởi tạo agent LangChain kèm InMemorySaver cho chế độ live tùy chọn."""

        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.prebuilt import create_react_agent

        model = build_chat_model(self.config.model)
        return create_react_agent(model=model, tools=[], checkpointer=InMemorySaver())
