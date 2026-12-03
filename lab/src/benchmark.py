from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

_FALLBACK_REFUSAL_CUES = (
    "chưa có thông tin",
    "không biết",
    "không nhớ",
    "chưa có dữ liệu",
)


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách hội thoại chuẩn từ file JSON UTF-8."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Chấm điểm recall 0 / 0.5 / 1 sau chuẩn hóa Unicode NFC và casefold."""

    if not expected:
        return 0.0
    normalized_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) and _norm(item) in normalized_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng heuristic offline trong khoảng [0, 5].

    Công thức gồm 3 thành phần:
    - Độ phủ fact kỳ vọng (0.0–3.5): 3.5 * (số fact khớp / tổng số fact kỳ vọng); nếu expected rỗng thì 1.5.
    - Độ ngắn gọn và hàm súc (0.0–1.0): dựa trên `estimate_tokens(answer)` (2–80 token: 1.0; 81–160: 0.7; >160: 0.4; <2: 0.2).
    - Cấu trúc và tính trực tiếp (0.0–0.5): có cấu trúc bullet/nhãn hoặc câu đầy đủ được +0.5;
      nếu không khớp fact nào và trả lời né tránh/không biết thì trần điểm là 1.0.
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    normalized_answer = _norm(cleaned)
    if expected:
        hits = sum(1 for item in expected if _norm(item) and _norm(item) in normalized_answer)
        coverage_score = 3.5 * (hits / len(expected))
    else:
        hits = 0
        coverage_score = 1.5

    tok = estimate_tokens(cleaned)
    if tok < 2:
        length_score = 0.2
    elif tok <= 80:
        length_score = 1.0
    elif tok <= 160:
        length_score = 0.7
    else:
        length_score = 0.4

    is_refusal = hits == 0 and any(cue in normalized_answer for cue in _FALLBACK_REFUSAL_CUES)
    if is_refusal:
        total = min(1.0, coverage_score + length_score)
    else:
        if "- " in cleaned or ":" in cleaned or len(cleaned) >= 12:
            structure_score = 0.5
        else:
            structure_score = 0.25
        total = coverage_score + length_score + structure_score

    return round(min(5.0, max(0.0, total)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy benchmark một agent theo đúng giao thức:
    - Nạp lần lượt từng conversation vào training thread riêng.
    - Ngay sau mỗi conversation, hỏi từng câu recall trên một thread mới hoàn toàn.
    - Cộng token, prompt tokens và compaction của toàn bộ training + recall threads.
    - Tính memory growth cho toàn bộ user trong suite.
    """

    unique_users: list[str] = []
    seen_users: set[str] = set()
    for conv in conversations:
        uid = str(conv["user_id"])
        if uid not in seen_users:
            seen_users.add(uid)
            unique_users.append(uid)

    initial_memory_bytes = sum(agent.memory_file_size(uid) for uid in unique_users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv["id"])
        train_thread = f"{conv_id}::train::{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{conv_idx}::{q_idx}"
            used_threads.append(recall_thread)
            question = str(item["question"])
            expected = list(item.get("expected_contains", []))
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0
    final_memory_bytes = sum(agent.memory_file_size(uid) for uid in unique_users)
    memory_growth_bytes = final_memory_bytes - initial_memory_bytes

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Định dạng danh sách `BenchmarkRow` thành bảng Markdown với đủ 6 chỉ số chuẩn."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(
        table_data,
        headers=headers,
        tablefmt="github",
        disable_numparse=[3, 4],
    )


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> str:
    """Chạy một suite trong thư mục state tạm sạch cho cả Baseline và Advanced."""

    total_turns = sum(len(c.get("turns", [])) for c in conversations)
    total_recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    conv_word = "conversation" if len(conversations) == 1 else "conversations"

    with tempfile.TemporaryDirectory(prefix="lab18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]

    header = (
        f"## {title} "
        f"({len(conversations)} {conv_word}, {total_turns} turns, {total_recalls} recall questions)"
    )
    return f"{header}\n\n{format_rows(rows)}"


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress ở chế độ offline với state sạch."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark", stress, config))


if __name__ == "__main__":
    main()
