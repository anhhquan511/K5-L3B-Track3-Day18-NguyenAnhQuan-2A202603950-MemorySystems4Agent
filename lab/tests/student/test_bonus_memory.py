from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    ControlledMemoryDecay,
    UserProfileStore,
    compute_decay_score,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _cfg(tmp_path: Path, confidence_threshold: float = 0.7):
    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / f"state_{str(confidence_threshold).replace('.', '_')}"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        confidence_threshold=confidence_threshold,
        live_mode=False,
    )


def test_bonus_b1_confidence_scoring_separates_certain_and_hedged() -> None:
    """Bonus B1: câu khẳng định rõ ràng có confidence >= 0.7, câu phỏng đoán < 0.7."""

    certain = extract_profile_updates_with_confidence("Mình đang sống ở Quy Nhơn.")
    hedged = extract_profile_updates_with_confidence("Có lẽ tháng sau mình sẽ chuyển sang sống ở Tokyo.")

    assert "location" in certain and certain["location"][0] == "Quy Nhơn"
    assert certain["location"][1] >= 0.7

    assert "location" in hedged and hedged["location"][0] == "Tokyo"
    assert hedged["location"][1] < 0.7

    assert extract_profile_updates("Có lẽ tháng sau mình sẽ chuyển sang sống ở Tokyo.", confidence_threshold=0.7) == {}
    assert extract_profile_updates("Có lẽ tháng sau mình sẽ chuyển sang sống ở Tokyo.", confidence_threshold=0.3) == {
        "location": "Tokyo"
    }


def test_bonus_b1_before_after_threshold_prevents_profile_pollution(tmp_path: Path) -> None:
    """Bonus B1 đối chứng trước/sau: threshold=0.7 chặn fact tin cậy thấp ghi đè hồ sơ thật."""

    turns = [
        "Mình tên là Minh Khôi. Mình đang sống ở Quy Nhơn.",
        "Có lẽ tháng sau mình sẽ chuyển sang sống ở Tokyo.",
        "Chắc là đồ uống yêu thích là trà đào.",
    ]

    # Trước (không lọc, threshold = 0.0): phỏng đoán ghi đè nơi ở thật và làm phình User.md
    no_filter = AdvancedAgent(_cfg(tmp_path, confidence_threshold=0.0), force_offline=True)
    for t in turns:
        no_filter.reply("khoi", "t1", t)
    ans_unfiltered = _norm(no_filter.reply("khoi", "t2", "Hiện tại mình đang ở đâu và thích đồ uống gì?")["response"])
    assert "tokyo" in ans_unfiltered and "quy nhơn" not in ans_unfiltered
    assert "trà đào" in ans_unfiltered

    # Sau (có lọc, threshold = 0.7): giữ nguyên Quy Nhơn, bỏ qua phỏng đoán Tokyo & trà đào
    filtered = AdvancedAgent(_cfg(tmp_path, confidence_threshold=0.7), force_offline=True)
    for t in turns:
        filtered.reply("khoi", "t1", t)
    ans_filtered = _norm(filtered.reply("khoi", "t2", "Hiện tại mình đang ở đâu và thích đồ uống gì?")["response"])
    assert "quy nhơn" in ans_filtered
    assert "tokyo" not in ans_filtered
    assert "trà đào" not in ans_filtered
    assert filtered.memory_file_size("khoi") < no_filter.memory_file_size("khoi")

    # Đính chính tường minh (confidence >= 0.95) vẫn cập nhật bình thường
    filtered.reply("khoi", "t3", "Mình đính chính: giờ mình chuyển sang sống ở Đà Lạt.")
    ans_after_correction = _norm(filtered.reply("khoi", "t4", "Hiện tại mình đang ở đâu?")["response"])
    assert "đà lạt" in ans_after_correction and "quy nhơn" not in ans_after_correction


def test_bonus_b2_deterministic_decay_and_reinforcement(tmp_path: Path) -> None:
    """Bonus B2: fact được củng cố sống lâu hơn; fact không nhắc lại bị loại giúp giảm kích thước User.md."""

    store = UserProfileStore(tmp_path / "profiles")
    decay = ControlledMemoryDecay(store=store, half_life_steps=10.0, min_score=0.35)

    # Bước 0: ghi 3 fact ban đầu
    decay.record_updates("user1", {"name": "Lan Anh", "location": "Huế", "favorite_drink": "trà sen"}, step=0)
    size_before = store.file_size("user1")

    # Bước 6 & 12: củng cố `location`
    decay.record_updates("user1", {"location": "Huế"}, step=6)
    decay.record_updates("user1", {"location": "Huế"}, step=12)

    # Bước 18: `name` và `favorite_drink` đã 18 bước chưa nhắc -> 0.5^(18/10) ≈ 0.287 < 0.35 (bị loại)
    # `location` được củng cố 2 lần, mới 6 bước -> 1.5 * 0.5^(6/10) ≈ 0.990 >= 0.35 (còn giữ)
    loc_score = compute_decay_score(decay.records["user1"]["location"], current_step=18, half_life_steps=10.0)
    drink_score = compute_decay_score(decay.records["user1"]["favorite_drink"], current_step=18, half_life_steps=10.0)
    assert loc_score > 0.9 and drink_score < 0.35

    pruned = decay.prune("user1", current_step=18)
    assert "favorite_drink" in pruned and "name" in pruned
    assert "location" not in pruned
    assert store.file_size("user1") < size_before
    facts_after = store.read_facts("user1")
    assert facts_after == {"location": "Huế"}


def test_bonus_b2_forgetting_risk_vs_pinned_core_identity(tmp_path: Path) -> None:
    """Bonus B2: minh họa nguy cơ quên fact còn đúng và cách giảm rủi ro bằng `pinned_keys`."""

    cfg_unpinned = _cfg(tmp_path / "unpinned")
    decay_unpinned = ControlledMemoryDecay(
        store=UserProfileStore(cfg_unpinned.state_dir / "profiles"),
        half_life_steps=8.0,
        min_score=0.35,
    )
    decay_unpinned.record_updates("u1", {"name": "Ngọc Linh", "favorite_food": "phở bò"}, step=0)
    pruned_unpinned = decay_unpinned.prune("u1", current_step=16)

    # Rủi ro: ngay cả tên thật vẫn còn đúng cũng bị quên nếu không ghim hoặc không nhắc lại
    assert "name" in pruned_unpinned
    agent_unpinned = AdvancedAgent(cfg_unpinned, force_offline=True)
    ans_lost = _norm(agent_unpinned.reply("u1", "fresh", "Mình tên gì?")["response"])
    assert "ngọc linh" not in ans_lost

    # Bảo vệ bằng `pinned_keys`: tên cốt lõi được giữ, sở thích ít nhắc vẫn decay để kiểm soát dung lượng
    cfg_pinned = _cfg(tmp_path / "pinned")
    decay_pinned = ControlledMemoryDecay(
        store=UserProfileStore(cfg_pinned.state_dir / "profiles"),
        half_life_steps=8.0,
        min_score=0.35,
        pinned_keys=frozenset({"name"}),
    )
    decay_pinned.record_updates("u1", {"name": "Ngọc Linh", "favorite_food": "phở bò"}, step=0)
    pruned_pinned = decay_pinned.prune("u1", current_step=16)

    assert "name" not in pruned_pinned and "favorite_food" in pruned_pinned
    agent_pinned = AdvancedAgent(cfg_pinned, force_offline=True)
    ans_kept = _norm(agent_pinned.reply("u1", "fresh", "Mình tên gì?")["response"])
    assert "ngọc linh" in ans_kept
