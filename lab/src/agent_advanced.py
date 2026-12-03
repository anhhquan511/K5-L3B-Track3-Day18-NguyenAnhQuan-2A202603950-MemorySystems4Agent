from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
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


def _is_question(message: str) -> bool:
    folded = normalize_text(message).casefold()
    return any(cue in folded for cue in _RECALL_INTENT_CUES)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B (Advanced): kết hợp within-session memory, persistent `User.md` và compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        """Tách không gian thread theo `user_id` để hai người dùng không bao giờ lẫn lịch sử."""

        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Điều phối giữa offline xác định và live mode tùy chọn; trả dict có key `response`."""

        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(scope) for scope in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Trích fact ổn định theo ngưỡng tin cậy trong config.
        updates = extract_profile_updates(
            message,
            confidence_threshold=self.config.confidence_threshold,
        )
        # 2. Ghi/cập nhật hồ sơ bền vững User.md (chỉ ghi khi có fact hợp lệ).
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Đưa lượt user vào compact memory (có tách namespace theo user_id).
        scoped_tid = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_tid, "user", message)

        # 4. Đo tải prompt gồm User.md + summary + recent messages (đã chứa message hiện tại đúng 1 lần).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Sinh hồi đáp xác định dựa trên hồ sơ bền vững + ngữ cảnh thread.
        answer = self._offline_response(user_id, thread_id, message, updated_keys=tuple(updates.keys()))

        # 6. Lưu hồi đáp assistant vào compact memory và cập nhật bộ đếm token.
        self.compact_memory.append(scoped_tid, "assistant", answer)

        turn_tokens = estimate_tokens(message) + estimate_tokens(answer)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": answer,
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Ước lượng tổng token prompt cho lượt hiện tại: User.md + summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        scoped_tid = self._scoped_thread_id(user_id, thread_id)
        ctx = self.compact_memory.context(scoped_tid)
        summary_text = str(ctx["summary"])
        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]

        total = estimate_tokens(profile_text) + estimate_tokens(summary_text)
        total += sum(estimate_tokens(item["content"]) for item in recent_messages)
        return total

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
        updated_keys: tuple[str, ...] = (),
    ) -> str:
        """Sinh câu trả lời xác định từ `User.md`, kết hợp `summary` và `recent messages`."""

        profile_text = self.profile_store.read_text(user_id)
        facts = self.profile_store.read_facts(user_id)
        scoped_tid = self._scoped_thread_id(user_id, thread_id)
        ctx = self.compact_memory.context(scoped_tid)
        summary_text = str(ctx["summary"])

        requested = _detect_requested_fields(message)
        if requested:
            lines: list[str] = []
            for key in requested:
                value = facts.get(key)
                if value:
                    label = PROFILE_FIELDS.get(key, key)
                    lines.append(f"- {label}: {value}")
            if lines:
                return "\n".join(lines)

        if _is_question(message):
            # Fallback tìm kiếm theo từ khoá trong hồ sơ tự do hoặc summary của thread hiện tại.
            query_words = {
                w for w in normalize_text(message).casefold().split() if len(w) >= 3
            }
            candidate_lines = [
                line.strip()
                for block in (profile_text, summary_text)
                for line in block.splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            matched = [
                line
                for line in candidate_lines
                if query_words and any(w in line.casefold() for w in query_words)
            ]
            if matched:
                return "\n".join(matched[:3])
            if facts:
                return "\n".join(
                    f"- {PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()
                )
            return "Mình chưa có thông tin đó trong hồ sơ hiện tại."

        if updated_keys:
            labels = ", ".join(PROFILE_FIELDS.get(k, k) for k in updated_keys)
            return f"Đã cập nhật hồ sơ ({labels})."
        return "Đã ghi nhận thông tin trong phiên."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Đường chạy live tùy chọn (bonus) khi bật LLM_PROVIDER có credentials."""

        from model_provider import input_tokens_from_usage, message_text, turn_messages

        updates = extract_profile_updates(
            message,
            confidence_threshold=self.config.confidence_threshold,
        )
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        scoped_tid = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_tid, "user", message)

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_tid)
        system_prompt = (
            "Bạn là trợ lý có bộ nhớ bền vững. Ưu tiên thông tin hiện tại trong hồ sơ:\n"
            f"{profile_text or '(chưa có hồ sơ)'}\n"
            f"Tóm tắt hội thoại trước đó:\n{ctx['summary'] or '(chưa có)'}"
        )

        result = self.langchain_agent.invoke(
            {"messages": [("system", system_prompt), ("user", message)]},
            config={"configurable": {"thread_id": scoped_tid}},
        )
        all_msgs = result.get("messages", [])
        latest = turn_messages(all_msgs)
        answer = message_text(all_msgs[-1]) if all_msgs else ""
        usage_prompt = input_tokens_from_usage(latest)
        prompt_tokens = (
            usage_prompt
            if usage_prompt is not None
            else self._estimate_prompt_context_tokens(user_id, thread_id)
        )

        self.compact_memory.append(scoped_tid, "assistant", answer)
        turn_tokens = estimate_tokens(message) + estimate_tokens(answer)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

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
