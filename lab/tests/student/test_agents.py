from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
import benchmark
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Tạo LabConfig cô lập trong `tmp_path` với ngưỡng compact nhỏ để dễ kiểm chứng."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Kiểm chứng CRUD đầy đủ trên `User.md`, cô lập user và chặn path traversal."""

    store = UserProfileStore(tmp_path / "profiles")

    # User chưa tồn tại trả chuỗi rỗng và kích thước 0
    assert store.read_text("sv_quan") == ""
    assert store.file_size("sv_quan") == 0

    # Ghi và đọc lại cho 2 user khác nhau
    path_a = store.write_text("sv_quan", "# User Profile\n\n- Nơi ở hiện tại: Đà Nẵng\n- Ghi chú: Đà Nẵng\n")
    store.write_text("sv_linh", "# User Profile\n\n- Nơi ở hiện tại: Cần Thơ\n")
    assert path_a.exists() and path_a.name == "User.md"
    assert "Đà Nẵng" in store.read_text("sv_quan")

    # edit_text chỉ thay lần xuất hiện đầu tiên và trả True/False đúng
    assert store.edit_text("sv_quan", "Đà Nẵng", "Huế") is True
    updated = store.read_text("sv_quan")
    assert "- Nơi ở hiện tại: Huế" in updated
    assert "- Ghi chú: Đà Nẵng" in updated
    assert store.edit_text("sv_quan", "chuỗi không tồn tại", "X") is False

    # User khác không bị ảnh hưởng và kích thước file khớp UTF-8 bytes
    assert "Cần Thơ" in store.read_text("sv_linh")
    assert store.file_size("sv_quan") == len(updated.encode("utf-8"))

    # Đường dẫn không an toàn bị từ chối hoặc không thể thoát khỏi root_dir
    for unsafe_id in ("../../escape", "..\\escape", "C:/escape"):
        try:
            candidate = store.path_for(unsafe_id)
        except ValueError:
            continue
        assert candidate.resolve().is_relative_to(store.root_dir.resolve())


def test_compact_trigger(tmp_path: Path) -> None:
    """Kiểm chứng compact kích hoạt khi vượt ngưỡng, giữ recent messages và kế thừa fact sớm."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread-long", "user", "Mình tên là Hải Đăng và mình đang sống ở Quy Nhơn.")
    for i in range(8):
        manager.append(
            "thread-long",
            "user",
            f"Bối cảnh thử nghiệm hội thoại dài để kiểm tra nén bộ nhớ vòng {i}. " * 8,
        )
    manager.append("thread-long", "user", "Tin nhắn gần nhất áp chót")
    manager.append("thread-long", "assistant", "Tin nhắn gần nhất cuối cùng")

    ctx = manager.context("thread-long")
    assert manager.compaction_count("thread-long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-long")
    assert len(ctx["messages"]) == cfg.compact_keep_messages
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất áp chót"},
        {"role": "assistant", "content": "Tin nhắn gần nhất cuối cùng"},
    ]
    assert "hải đăng" in _norm(str(ctx["summary"]))
    assert "quy nhơn" in _norm(str(ctx["summary"]))

    # Thread khác hoàn toàn độc lập
    manager.append("thread-short", "user", "Xin chào ngắn")
    assert manager.compaction_count("thread-short") == 0
    assert manager.context("thread-short")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Kiểm chứng Advanced nhớ qua phiên mới (kể cả sau khi tạo lại instance) còn Baseline quên."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Minh Tuấn. Mình đang sống ở Quy Nhơn. Đồ uống yêu thích là trà ô long."
    baseline.reply("minh_tuan", "session-1", intro)
    advanced.reply("minh_tuan", "session-1", intro)

    # Trong cùng thread, Baseline vẫn nhớ
    same_thread_base = _norm(baseline.reply("minh_tuan", "session-1", "Mình tên gì?")["response"])
    assert "minh tuấn" in same_thread_base

    # Sang thread mới, Baseline phải quên và không tạo User.md
    new_thread_base = _norm(
        baseline.reply("minh_tuan", "session-2", "Mình tên gì, ở đâu và thích đồ uống gì?")["response"]
    )
    assert "minh tuấn" not in new_thread_base
    assert "quy nhơn" not in new_thread_base
    assert baseline.memory_file_size("minh_tuan") == 0

    # Khởi tạo lại AdvancedAgent hoàn toàn mới từ cùng state_dir -> vẫn đọc đúng từ User.md
    restarted = AdvancedAgent(cfg, force_offline=True)
    assert restarted.memory_file_size("minh_tuan") > 0
    recalled = _norm(
        restarted.reply("minh_tuan", "session-2", "Mình tên gì, ở đâu và thích đồ uống gì?")["response"]
    )
    assert "minh tuấn" in recalled
    assert "quy nhơn" in recalled
    assert "trà ô long" in recalled


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """So sánh trực tiếp prompt tokens giữa Baseline và Advanced trên một thread dài."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = (
            f"Lượt {idx}: Báo cáo kỹ thuật về kiến trúc bộ nhớ ba lớp, nén ngữ cảnh dài hạn "
            "và đánh đổi giữa độ chính xác truy xuất với chi phí prompt. " * 6
        )
        baseline.reply("stress_user", "long-thread", turn)
        advanced.reply("stress_user", "long-thread", turn)

    assert baseline.compaction_count("long-thread") == 0
    assert advanced.compaction_count("long-thread") > 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


def test_non_dataset_correction_noise_and_unknown_location(tmp_path: Path) -> None:
    """Ca ngoài dataset: địa danh mới, correction nghề/nơi ở, nhiễu công tác/đùa và câu hỏi."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u_ext", "t1", "Mình tên là Thu Hà. Mình đang sống ở Bình Dương và đang làm data scientist.")
    agent.reply("u_ext", "t1", "Mình đính chính: không còn ở Bình Dương nữa, giờ chuyển sang sống ở Quy Nhơn.")
    agent.reply("u_ext", "t1", "Singapore chỉ là nơi đi công tác 3 ngày, mình không sống ở đó.")
    agent.reply("u_ext", "t1", "Mình không còn làm data scientist nữa, giờ chuyển sang AI researcher.")
    agent.reply("u_ext", "t1", "Quản lý dự án chỉ là câu đùa, nghề của mình vẫn là AI researcher.")
    agent.reply("u_ext", "t2", "Mình có sống ở Bình Dương không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    answer = _norm(restarted.reply("u_ext", "t3", "Tên mình, nơi ở hiện tại và nghề nghiệp hiện tại là gì?")["response"])
    assert "thu hà" in answer
    assert "quy nhơn" in answer
    assert "ai researcher" in answer
    assert "bình dương" not in answer
    assert "singapore" not in answer
    assert "data scientist" not in answer
    assert "quản lý dự án" not in answer


def test_same_thread_id_isolation_between_different_users(tmp_path: Path) -> None:
    """Hai user dùng cùng một thread_id không được lẫn hồ sơ hay bộ nhớ nén của nhau."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("alice", "shared-thread", "Mình tên là Lan Phương. Mình đang sống ở Đà Lạt.")
    agent.reply("bob", "shared-thread", "Mình tên là Quốc Bảo. Mình đang sống ở Hải Phòng.")

    ans_alice = _norm(agent.reply("alice", "fresh-a", "Mình tên gì và ở đâu?")["response"])
    ans_bob = _norm(agent.reply("bob", "fresh-b", "Mình tên gì và ở đâu?")["response"])

    assert "lan phương" in ans_alice and "đà lạt" in ans_alice
    assert "quốc bảo" not in ans_alice and "hải phòng" not in ans_alice
    assert "quốc bảo" in ans_bob and "hải phòng" in ans_bob
    assert "lan phương" not in ans_bob and "đà lạt" not in ans_bob


def test_benchmark_reproducibility_with_clean_state(tmp_path: Path) -> None:
    """Chạy benchmark hai lần trên state sạch độc lập phải cho kết quả giống hệt nhau."""

    root = Path(__file__).resolve().parents[3]
    conversations = benchmark.load_conversations(root / "lab/raw-data/advanced_long_context.json")

    def run_once(subdir: str):
        cfg = replace(load_config(root), state_dir=tmp_path / subdir, live_mode=False)
        base = BaselineAgent(cfg, force_offline=True)
        adv = AdvancedAgent(cfg, force_offline=True)
        return (
            benchmark.run_agent_benchmark("Baseline", base, conversations, cfg),
            benchmark.run_agent_benchmark("Advanced", adv, conversations, cfg),
        )

    run1 = run_once("run1")
    run2 = run_once("run2")
    assert run1 == run2
    assert run1[1].recall_score > run1[0].recall_score
    assert run1[1].prompt_tokens_processed < run1[0].prompt_tokens_processed
