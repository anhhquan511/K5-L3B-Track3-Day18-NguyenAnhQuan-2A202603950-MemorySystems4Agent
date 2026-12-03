from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from pathlib import Path

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_KEY = {label.casefold(): key for key, label in PROFILE_FIELDS.items()}
_WINDOWS_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

# Các từ khoá nghi vấn / yêu cầu recall -> không trích làm fact mới.
_QUESTION_MARKERS = (
    "phải không",
    "đúng không",
    "là gì",
    "ở đâu",
    "làm nghề gì",
    "nuôi con gì",
    "như thế nào",
    "tên gì",
    "đâu mới là",
    "có biết",
    "có sống ở",
    "có còn ở",
    "nhắc lại giúp",
    "nhắc lại style",
    "bạn có thể nhắc lại",
    "bạn thử nhớ lại",
    "tóm tắt ngắn về mình",
    "mô tả ngắn gọn mình là ai",
)

# Từ khoá thể hiện sự phỏng đoán / không chắc chắn (Bonus B1: confidence thấp).
_HEDGE_MARKERS = (
    "có lẽ",
    "chắc là",
    "chắc sẽ",
    "có thể sẽ",
    "đang cân nhắc",
    "định chuyển",
    "dự định",
    "không chắc",
    "nghe nói",
    "hình như",
    "maybe",
    "might",
    "probably",
    "thinking about",
)

# Từ khoá nhiễu / câu đùa / phủ định / ví dụ cũ.
_NOISE_JOKE_MARKERS = (
    "chỉ là câu đùa",
    "câu đùa",
    "nói đùa",
    "đùa với",
    "đùa thôi",
    "hay là chuyển sang",
    "giả sử",
    "ví dụ cũ",
    "thông tin cũ",
    "đừng nói",
    "đừng lấy",
)

_LOCATION_NOISE_MARKERS = (
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "công tác",
    "du lịch",
    "chỉ ghé",
    "không sống ở",
    "không còn ở",
    "không phải nơi ở",
    "lúc đầu mình nói",
    "trước đó có nhắc",
    "trước đây",
    "từng ở",
    "ngày xưa ở",
    "ví dụ cũ",
    "đừng lấy",
)

_PROFESSION_NEGATION_MARKERS = (
    "không còn làm",
    "không còn là",
    "chứ không còn",
    "chứ không phải",
    "không phải là",
    "nghề cũ",
    "thông tin cũ",
    "đừng nói",
    "câu đùa",
    "đùa với",
    "hay là chuyển sang",
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "sạch",
    "thử",
    "quen",
    "bài",
    "lab",
    "rõ",
    "đẹp",
    "tăng",
    "giảm",
    "mất",
    "sai",
    "đúng",
    "nhiều",
    "ít",
    "gì",
    "sao",
    "lại",
    "thêm",
    "cho",
    "ra",
    "nên",
    "chậm",
    "nhanh",
    "nổi",
    "khó",
    "dễ",
    "mới",
    "cũ",
    "hiện",
    "nghiệp",
    "nhé",
    "nha",
    "nữa",
    "sống",
    "ở",
)

_STYLE_TRAITS: tuple[tuple[str, str], ...] = (
    ("3 bullet", "3 bullet"),
    ("bullet ngắn", "bullet ngắn"),
    ("có bullet", "có bullet"),
    ("ngắn gọn", "ngắn gọn"),
    ("câu trả lời ngắn", "ngắn gọn"),
    ("câu trả lời gọn", "ngắn gọn"),
    ("rõ ý", "rõ ý"),
    ("có cấu trúc", "có cấu trúc"),
    ("ví dụ thực tế", "có ví dụ thực tế"),
    ("ví dụ thực chiến", "có ví dụ thực chiến"),
    ("ví dụ số liệu", "có ví dụ số liệu minh họa"),
    ("trade-off", "ưu tiên so sánh trade-off"),
    ("định lượng", "có phần định lượng"),
    ("đừng lan man", "không lan man"),
    ("quá lan man", "không lan man"),
)

_INTEREST_TERMS: tuple[tuple[str, str], ...] = (
    ("python", "Python"),
    ("ai ứng dụng", "AI ứng dụng"),
    ("ai agent", "AI agent"),
    ("mlops", "MLOps"),
    ("rag", "RAG"),
    ("evaluation", "evaluation"),
    ("benchmark memory", "benchmark memory"),
    ("memory architecture", "memory architecture"),
    ("async python", "async Python"),
    ("data engineering", "data engineering"),
    ("machine learning", "Machine Learning"),
    ("deep learning", "Deep Learning"),
    ("rust", "Rust"),
    ("golang", "Golang"),
    ("kubernetes", "Kubernetes"),
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[,;:]|\b(?:chứ|nhưng|tuy nhiên|mặc dù|dù|còn)\b",
    re.IGNORECASE,
)

_NAME_STOPWORDS = {
    "gì", "chi", "nào", "không", "sao", "đâu", "ai", "nhỉ", "nhé", "nha",
    "hiện", "đang", "ở", "và", "làm", "nghề", "là", "có", "thích", "muốn",
}

_NAME_CAP_RE = re.compile(
    r"(?:(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?|tên\s+(?:của\s+)?(?:mình|tôi|em|anh|chị)\s+(?:là\s+)?|(?:^|[,:]\s*)tên\s+)"
    r"([A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*){0,3})"
)
_NAME_FALLBACK_RE = re.compile(
    r"(?:(?:mình|tôi|em|anh|chị)\s+tên\s+là\s+|tên\s+(?:của\s+)?(?:mình|tôi|em|anh|chị)\s+là\s+|my name is\s+|call me\s+)"
    r"([\wÀ-ỹĐđ]+(?:\s+[\wÀ-ỹĐđ]+){0,2})",
    re.IGNORECASE,
)

_LOCATION_TRANSITION_RE = re.compile(
    r"(?:cập nhật\s+nơi ở|nơi ở\s+đã\s+cập nhật|chuyển|đổi\s+nơi ở)\s*(?:từ\s+.+?\s+)?(?:sang|tới|đến|về)\s+(?:sống\s+ở\s+|ở\s+)?(.+)",
    re.IGNORECASE,
)
_LOCATION_TRANSITION_EXPLICIT_PLACE_RE = re.compile(
    r"(?:nơi ở|sống\s+ở|sống\s+tại|sang\s+ở|đến\s+ở|chuyển\s+về)",
    re.IGNORECASE,
)
_LOCATION_EXPLICIT_RE = re.compile(
    r"(?:(?:mình|tôi|em)\s+(?:đang\s+|vẫn\s+|hiện\s+(?:đang\s+)?)?(?:sống\s+(?:ở|tại)|ở)|"
    r"nơi ở(?:\s+hiện tại)?\s+(?:của\s+(?:mình|tôi)\s+)?(?:là|ở)|"
    r"hiện\s+(?:đang\s+)?(?:sống\s+ở|ở))\s+"
    r"([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*){0,3})",
)

_PROFESSION_EXPLICIT_RE = re.compile(
    r"(?:nghề(?:\s+nghiệp)?(?:\s+(?:của\s+(?:mình|tôi)|hiện tại))?\s+(?:thì\s+)?(?:vẫn\s+)?là\s+|"
    r"(?:mình|tôi|và)\s+(?:hiện\s+)?(?:đang\s+|vẫn\s+)?làm\s+|"
    r"(?:giờ\s+|hiện\s+)?(?:mình\s+|tôi\s+)?chuyển\s+sang\s+(?:làm\s+)?|"
    r"(?:^|[,:]\s*)nghề\s+(?!nghiệp\b|cũ\b|mới\b|hiện\b))"
    r"([A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9\s/+-]{1,45})",
    re.IGNORECASE,
)

_DRINK_RE = re.compile(
    r"(?:đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+|"
    r"(?:mình|tôi)\s+(?:thích|hay|vẫn)\s+uống\s+|"
    r"favorite drink is\s+)"
    r"([^.,;!?]+)",
    re.IGNORECASE,
)
_FOOD_RE = re.compile(
    r"(?:món(?:\s+ăn)?\s+(?:yêu thích|ruột)(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+|"
    r"(?:mình|tôi)\s+(?:thích|mê)\s+ăn\s+|"
    r"favorite food is\s+)"
    r"([^.,;!?]+)",
    re.IGNORECASE,
)
_FOOD_RUOT_RE = re.compile(
    r"ăn\s+([^.,;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
    re.IGNORECASE,
)
_PET_RE = re.compile(
    r"(?:(?:mình|tôi)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:(?:bé|con|chú|em)\s+)?|"
    r"thú cưng(?:\s+của\s+(?:mình|tôi))?\s+là\s+|"
    r"(?:my pet is|i have a pet)\s+)"
    r"([^.,;!?]+)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Ước lượng số token xác định dựa trên độ dài chuỗi chuẩn hóa (~4 ký tự/token).

    Trả về 0 cho chuỗi rỗng hoặc chỉ gồm khoảng trắng, và số nguyên dương cho văn bản có nội dung.
    """

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def _sanitize_user_dir(user_id: str) -> str:
    """Chuẩn hóa và kiểm tra an toàn user_id để ngăn path traversal và trùng thư mục."""

    raw = (user_id or "").strip()
    if not raw:
        raise ValueError("user_id must not be empty")
    if (
        ".." in raw
        or "/" in raw
        or "\\" in raw
        or ":" in raw
        or "\x00" in raw
        or raw in {".", ".."}
    ):
        raise ValueError(f"Unsafe user_id rejected: {user_id!r}")
    if raw.casefold() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Reserved user_id rejected: {user_id!r}")

    if re.fullmatch(r"[a-z0-9_-]+", raw):
        return raw

    slug = re.sub(r"[^a-z0-9_-]+", "_", raw.casefold()).strip("_") or "user"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def _format_profile_markdown(facts: dict[str, str]) -> str:
    """Định dạng dict fact thành nội dung Markdown gọn, dễ đọc cho `User.md`."""

    lines = ["# User Profile", ""]
    ordered_keys = [k for k in PROFILE_FIELDS if k in facts and facts[k].strip()]
    extra_keys = [k for k in facts if k not in PROFILE_FIELDS and facts[k].strip()]
    for key in (*ordered_keys, *extra_keys):
        label = PROFILE_FIELDS.get(key, key)
        lines.append(f"- {label}: {facts[key].strip()}")
    return "\n".join(lines) + "\n"


def parse_profile_facts(markdown_text: str) -> dict[str, str]:
    """Đọc các dòng `- <Label>: <Value>` từ nội dung `User.md` thành dict."""

    facts: dict[str, str] = {}
    for raw_line in (markdown_text or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("- ") or ":" not in line:
            continue
        label_part, value_part = line[2:].split(":", 1)
        label = normalize_text(label_part)
        value = normalize_text(value_part)
        if not label or not value:
            continue
        key = _LABEL_TO_KEY.get(label.casefold(), label.casefold())
        facts[key] = value
    return facts


def _merge_csv_values(existing: str, incoming: str, max_items: int = 8) -> str:
    """Gộp danh sách phần tử phân tách bằng dấu phẩy mà không trùng lặp (không phân biệt hoa thường)."""

    items: list[str] = []
    seen: set[str] = set()
    for source in (existing, incoming):
        for raw_part in source.split(","):
            part = normalize_text(raw_part)
            if not part:
                continue
            folded = part.casefold()
            if folded in seen:
                continue
            seen.add(folded)
            items.append(part)
            if len(items) >= max_items:
                return ", ".join(items)
    return ", ".join(items)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` with per-user isolation and path containment."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        root = self.root_dir.resolve()
        safe_dir = _sanitize_user_dir(user_id)
        candidate = (root / safe_dir / "User.md").resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"Profile path escapes root_dir for user_id: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        path.write_text(updated, encoding="utf-8", newline="\n")
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Cập nhật các fact mới vào `User.md`, giữ tính nhất quán khi correction xảy ra."""

        clean_updates = {k: normalize_text(v) for k, v in updates.items() if normalize_text(v)}
        if not clean_updates:
            return None

        existing_text = self.read_text(user_id)
        facts = parse_profile_facts(existing_text)

        changed = False
        for key, value in clean_updates.items():
            old_value = facts.get(key)
            if key in {"interests", "response_style"} and old_value:
                merged = _merge_csv_values(old_value, value)
                if merged != old_value:
                    facts[key] = merged
                    changed = True
            else:
                if old_value != value:
                    facts[key] = value
                    changed = True

        if not changed and existing_text:
            return self.path_for(user_id)

        # Nếu chỉ cập nhật 1 dòng đã có sẵn trong file chuẩn, dùng edit_text trực tiếp.
        if existing_text.startswith("# User Profile"):
            new_content = _format_profile_markdown(facts)
            if len(clean_updates) == 1:
                only_key = next(iter(clean_updates))
                label = PROFILE_FIELDS.get(only_key, only_key)
                old_facts = parse_profile_facts(existing_text)
                if only_key in old_facts:
                    old_line = f"- {label}: {old_facts[only_key]}"
                    new_line = f"- {label}: {facts[only_key]}"
                    if self.edit_text(user_id, old_line, new_line):
                        return self.path_for(user_id)
            return self.write_text(user_id, new_content)

        return self.write_text(user_id, _format_profile_markdown(facts))


def _is_question_or_recall_prompt(sentence: str) -> bool:
    folded = sentence.casefold().strip()
    if not folded:
        return True
    if folded.endswith("?"):
        return True
    return any(marker in folded for marker in _QUESTION_MARKERS)


def _clause_confidence(sentence_folded: str, base: float = 0.90) -> float:
    """Tính độ tin cậy (0..1) của fact; câu phỏng đoán/do dự có độ tin cậy thấp hơn ngưỡng mặc định."""

    if any(marker in sentence_folded for marker in _HEDGE_MARKERS):
        return min(base, 0.45)
    if any(cue in sentence_folded for cue in ("đính chính", "cập nhật", "không còn", "hiện tại", "lần cuối")):
        return max(base, 0.95)
    return base


def _clean_tail(value: str, stop_patterns: tuple[str, ...]) -> str:
    cleaned = normalize_text(value)
    for pattern in stop_patterns:
        cleaned = re.split(pattern, cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    cleaned = cleaned.strip(" .,;:!?\"'()")
    return normalize_text(cleaned)


def _extract_name(sentence: str) -> str | None:
    for pattern in (_NAME_CAP_RE, _NAME_FALLBACK_RE):
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = match.group(1).strip(" .,;:!?\"'")
        tokens = candidate.split()
        kept: list[str] = []
        for token in tokens:
            if token.casefold() in _NAME_STOPWORDS:
                break
            kept.append(token)
        cleaned = " ".join(kept).strip()
        if cleaned and len(cleaned) >= 2:
            return cleaned
    return None


def _extract_location(sentence: str) -> tuple[str, float] | None:
    folded_sentence = sentence.casefold()
    if "nếu " in folded_sentence and ("đừng lấy" in folded_sentence or "ví dụ cũ" in folded_sentence):
        return None

    clauses = [normalize_text(c) for c in _CLAUSE_SPLIT_RE.split(sentence) if normalize_text(c)]
    best: tuple[str, float] | None = None

    for clause in clauses:
        cf = clause.casefold()
        # Ưu tiên mẫu chuyển đổi tường minh: "từ <cũ> sang <mới>"
        trans = _LOCATION_TRANSITION_RE.search(clause)
        if trans:
            tail = trans.group(1)
            locs = find_known_locations(tail)
            if locs:
                best = (locs[0][0], _clause_confidence(cf, 0.95))
                continue
            if _LOCATION_TRANSITION_EXPLICIT_PLACE_RE.search(clause):
                cap = re.match(r"([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*){0,3})", tail.strip())
                if cap:
                    best = (cap.group(1).strip(), _clause_confidence(cf, 0.95))
                    continue

        # Bỏ qua mệnh đề phủ định, đi họp, công tác, nhắc lại quá khứ
        if any(marker in cf for marker in _LOCATION_NOISE_MARKERS):
            continue

        # Kiểm tra địa danh đã biết với ngữ cảnh cư trú/làm việc hiện tại
        locs = find_known_locations(clause)
        if locs:
            has_residence_cue = any(
                cue in cf
                for cue in (
                    "sống ở",
                    "sống tại",
                    "mình ở",
                    "tôi ở",
                    "đang ở",
                    "vẫn ở",
                    "hiện ở",
                    "nơi ở",
                    "chuyển sang",
                    "chuyển đến",
                    "chuyển về",
                    "đang làm việc ở",
                    "làm việc tại",
                )
            )
            if has_residence_cue:
                best = (locs[-1][0], _clause_confidence(cf, 0.92))
                continue

        # Fallback tổng quát cho địa danh ngoài danh sách KNOWN_LOCATIONS
        explicit = _LOCATION_EXPLICIT_RE.search(clause)
        if explicit:
            candidate = _clean_tail(
                explicit.group(1),
                (r"\s+(?:trong|vài|từ|để|nhưng|chứ|và|với|khi|nên)\b",),
            )
            if candidate and candidate.casefold() not in {"đó", "đây", "đâu", "nhà", "quán"}:
                best = (candidate, _clause_confidence(cf, 0.90))

    return best


def _extract_profession(sentence: str) -> tuple[str, float] | None:
    folded_sentence = sentence.casefold()
    if "giống case" in folded_sentence:
        return None
    if any(marker in folded_sentence for marker in ("nói đùa", "đùa với", "chỉ là câu đùa", "hay là chuyển sang")):
        # Chỉ bỏ mệnh đề đùa, vẫn xử lý mệnh đề khẳng định nghề thật nếu có (vd: "PM chỉ là câu đùa, nghề của mình vẫn là backend engineer.")
        pass

    clauses = [normalize_text(c) for c in _CLAUSE_SPLIT_RE.split(sentence) if normalize_text(c)]
    best: tuple[str, float] | None = None

    for clause in clauses:
        cf = clause.casefold()
        if any(marker in cf for marker in _PROFESSION_NEGATION_MARKERS):
            continue
        match = _PROFESSION_EXPLICIT_RE.search(clause)
        if not match:
            continue
        candidate = _clean_tail(
            match.group(1),
            (
                r"\s+(?:cho|tại|ở|với|nữa|nhé|nha|để|vì|khi|nên|mà|vẫn|không đổi|thôi)\b",
            ),
        )
        if not candidate:
            continue
        first_word = candidate.split()[0].casefold()
        if first_word in _NON_PROFESSION_PREFIXES or len(candidate) < 3:
            continue
        # Bỏ qua nếu candidate thực chất là địa danh (vd: "chuyển sang Huế")
        if any(loc.casefold() == candidate.casefold() for loc in KNOWN_LOCATIONS):
            continue
        if candidate.casefold().startswith(("sống ", "ở ")):
            continue
        best = (candidate, _clause_confidence(cf, 0.92))

    return best


def _extract_response_style(sentence: str) -> tuple[str, float] | None:
    cf = sentence.casefold()
    has_style_context = any(
        cue in cf
        for cue in (
            "trả lời",
            "style",
            "giải thích",
            "trình bày",
            "bullet",
            "lan man",
            "trade-off",
            "ví dụ thực",
            "định lượng",
        )
    )
    has_pref_cue = any(
        cue in cf
        for cue in ("muốn", "thích", "hãy", "ưu tiên", "nhớ", "giữ", "đừng", "cần", "nên")
    )
    if not (has_style_context and has_pref_cue):
        return None

    matched: list[str] = []
    seen: set[str] = set()
    for cue, canonical in _STYLE_TRAITS:
        if cue in cf and canonical.casefold() not in seen:
            seen.add(canonical.casefold())
            matched.append(canonical)

    if matched:
        return (", ".join(matched), _clause_confidence(cf, 0.90))

    # Fallback tổng quát cho style ngoài danh sách gợi ý
    generic = re.search(
        r"(?:muốn\s+(?:bạn\s+)?trả lời|hãy\s+trả lời|style\s+trả lời(?:\s+của\s+(?:mình|tôi))?\s+là)\s+(?:theo\s+dạng\s+|thành\s+|bằng\s+)?([^.,;!?]{4,60})",
        sentence,
        re.IGNORECASE,
    )
    if generic:
        cleaned = _clean_tail(generic.group(1), (r"\s+(?:nhé|nha|khi|nếu|vì|cho mình|giúp mình)\b",))
        if cleaned and cleaned.casefold() not in {"thích", "mình thích", "tôi thích"}:
            return (cleaned, _clause_confidence(cf, 0.85))
    return None


def _extract_interests(sentence: str) -> tuple[str, float] | None:
    cf = sentence.casefold()
    has_interest_cue = any(
        cue in cf
        for cue in (
            "mình thích",
            "tôi thích",
            "quan tâm",
            "học thêm về",
            "ôn lại",
            "dài hạn:",
            "vẫn thích",
        )
    )
    if not has_interest_cue:
        return None
    if any(
        skip in cf
        for skip in (
            "thích tin này",
            "thích cách giải thích",
            "thích kiểu khái quát",
            "cách mình thích hơn",
            "mình thích so sánh",
            "thích markdown vì",
        )
    ):
        return None

    found: list[str] = []
    seen: set[str] = set()
    for cue, canonical in _INTEREST_TERMS:
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", cf):
            if canonical.casefold() not in seen:
                seen.add(canonical.casefold())
                found.append(canonical)
    if found:
        return (", ".join(found), _clause_confidence(cf, 0.88))

    # Fallback tổng quát: "mình thích ngôn ngữ/chủ đề ..." hoặc "quan tâm đến ..."
    generic = re.search(
        r"(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|(?:mình|tôi)\s+thích\s+(?:ngôn ngữ|chủ đề|lĩnh vực))\s+([^.,;!?]{2,50})",
        sentence,
        re.IGNORECASE,
    )
    if generic:
        cleaned = _clean_tail(generic.group(1), (r"\s+(?:vì|nhưng|nên|khi|để|hơn là)\b",))
        if cleaned and not any(w in cleaned.casefold() for w in ("câu trả lời", "ăn ", "uống ")):
            return (cleaned, _clause_confidence(cf, 0.82))
    return None


def _extract_drink(sentence: str) -> tuple[str, float] | None:
    match = _DRINK_RE.search(sentence)
    if not match:
        return None
    cleaned = _clean_tail(
        match.group(1),
        (r"\s+(?:như cũ|nhưng|mỗi|vào|buổi|để|vì|cho|khi)\b",),
    )
    if not cleaned or cleaned.casefold() in {"gì", "nước"}:
        return None
    return (cleaned, _clause_confidence(sentence.casefold(), 0.90))


def _extract_food(sentence: str) -> tuple[str, float] | None:
    match = _FOOD_RE.search(sentence) or _FOOD_RUOT_RE.search(sentence)
    if not match:
        return None
    cleaned = _clean_tail(
        match.group(1),
        (r"\s+(?:nhưng|vì|vào|buổi|cho|khi|ở)\b",),
    )
    if not cleaned or cleaned.casefold() in {"gì", "cơm"}:
        return None
    return (cleaned, _clause_confidence(sentence.casefold(), 0.90))


def _extract_pet(sentence: str) -> tuple[str, float] | None:
    match = _PET_RE.search(sentence)
    if not match:
        return None
    cleaned = _clean_tail(
        match.group(1),
        (r"\s+(?:vì|nhưng|và nó|rất|khá)\b",),
    )
    if not cleaned or "gì" in cleaned.casefold():
        return None
    return (cleaned, _clause_confidence(sentence.casefold(), 0.90))


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Trích xuất các fact hồ sơ ổn định kèm điểm tin cậy (0.0–1.0).

    Hỗ trợ Bonus B1 (confidence threshold): lời khẳng định rõ ràng hoặc đính chính nhận
    điểm tin cậy cao (~0.85–0.95), lời phỏng đoán/do dự nhận điểm thấp (~0.45),
    còn câu hỏi và nhiễu bị loại bỏ hoàn toàn.
    """

    results: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question_or_recall_prompt(sentence):
            continue
        sf = sentence.casefold()

        # Tên
        if not any(m in sf for m in ("chỉ là câu đùa", "đùa với")):
            name = _extract_name(sentence)
            if name:
                results["name"] = (name, _clause_confidence(sf, 0.94))

        # Nơi ở hiện tại
        loc = _extract_location(sentence)
        if loc:
            results["location"] = loc

        # Nghề nghiệp hiện tại
        prof = _extract_profession(sentence)
        if prof:
            results["profession"] = prof

        # Style trả lời
        style = _extract_response_style(sentence)
        if style:
            if "response_style" in results:
                prev_val, prev_conf = results["response_style"]
                results["response_style"] = (
                    _merge_csv_values(prev_val, style[0]),
                    max(prev_conf, style[1]),
                )
            else:
                results["response_style"] = style

        # Mối quan tâm kỹ thuật
        interests = _extract_interests(sentence)
        if interests:
            if "interests" in results:
                prev_val, prev_conf = results["interests"]
                results["interests"] = (
                    _merge_csv_values(prev_val, interests[0]),
                    max(prev_conf, interests[1]),
                )
            else:
                results["interests"] = interests

        # Đồ uống yêu thích
        drink = _extract_drink(sentence)
        if drink:
            results["favorite_drink"] = drink

        # Món ăn yêu thích
        food = _extract_food(sentence)
        if food:
            results["favorite_food"] = food

        # Thú cưng
        pet = _extract_pet(sentence)
        if pet:
            results["pet"] = pet

    return results


def extract_profile_updates(message: str, confidence_threshold: float = 0.7) -> dict[str, str]:
    """Chuyển văn bản người dùng thành dict các fact ổn định đạt ngưỡng tin cậy."""

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, conf) in scored.items()
        if conf >= confidence_threshold
    }


def _compact_snippet(text: str, max_chars: int = 80) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _parse_existing_summary(summary_text: str) -> tuple[dict[str, str], list[str]]:
    """Tách summary cũ thành (pinned_facts, highlights) để kế thừa khi compact nhiều lần."""

    facts: dict[str, str] = {}
    highlights: list[str] = []
    for raw_line in (summary_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Facts:"):
            body = line[len("Facts:") :].strip()
            for pair in body.split(" | "):
                if ":" not in pair:
                    continue
                label_part, val_part = pair.split(":", 1)
                label = normalize_text(label_part)
                val = normalize_text(val_part)
                if label and val:
                    key = _LABEL_TO_KEY.get(label.casefold(), label.casefold())
                    facts[key] = val
        elif line.startswith("- "):
            item = normalize_text(line[2:])
            if item:
                highlights.append(item)
    return facts, highlights


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tạo bản tóm tắt gọn cho các message cũ, bảo toàn fact ổn định và giới hạn kích thước.

    Hỗ trợ kế thừa summary trước đó (qua message có `role == "summary"`) để các lần compact
    sau không làm rơi fact quan trọng đã xuất hiện sớm trong hội thoại.
    """

    if not messages:
        return ""

    pinned_facts: dict[str, str] = {}
    highlights: list[str] = []
    seen_prefixes: set[str] = set()

    def _add_highlight(snippet: str) -> None:
        if not snippet:
            return
        prefix_key = snippet[:36].casefold()
        if prefix_key in seen_prefixes:
            return
        seen_prefixes.add(prefix_key)
        highlights.append(snippet)

    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            prev_facts, prev_highlights = _parse_existing_summary(str(msg.get("content", "")))
            pinned_facts.update(prev_facts)
            for item in prev_highlights:
                _add_highlight(item)
            continue

        if role == "user":
            updates = extract_profile_updates(content)
            for key, val in updates.items():
                if key in {"interests", "response_style"} and key in pinned_facts:
                    pinned_facts[key] = _merge_csv_values(pinned_facts[key], val, max_items=5)
                else:
                    pinned_facts[key] = val
            _add_highlight(_compact_snippet(content, max_chars=72))

    # Giữ số lượng highlight trong giới hạn max_items (ưu tiên giữ điểm neo đầu + mới nhất)
    if max_items > 0 and len(highlights) > max_items:
        keep_head = max(1, max_items // 2)
        keep_tail = max_items - keep_head
        highlights = highlights[:keep_head] + (highlights[-keep_tail:] if keep_tail > 0 else [])

    lines: list[str] = []
    if pinned_facts:
        ordered = [k for k in PROFILE_FIELDS if k in pinned_facts]
        extras = [k for k in pinned_facts if k not in PROFILE_FIELDS]
        fact_parts = [f"{PROFILE_FIELDS.get(k, k)}: {pinned_facts[k]}" for k in (*ordered, *extras)]
        lines.append("Facts: " + " | ".join(fact_parts))

    for item in highlights:
        lines.append(f"- {item}")

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Quản lý bộ nhớ hội thoại theo thread với cơ chế nén phần lịch sử cũ khi vượt ngưỡng."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry["summary"])
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._thread_tokens(entry) > self.threshold_tokens and len(messages) > self.keep_messages:
            keep = max(0, self.keep_messages)
            older = messages[:-keep] if keep > 0 else list(messages)
            recent = messages[-keep:] if keep > 0 else []
            if older:
                to_summarize: list[dict[str, str]] = []
                existing_summary = str(entry["summary"])
                if existing_summary:
                    to_summarize.append({"role": "summary", "content": existing_summary})
                to_summarize.extend(older)
                max_highlights = 4 if self.threshold_tokens <= 200 else 6
                entry["summary"] = summarize_messages(to_summarize, max_items=max_highlights)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if entry is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": list(entry["messages"]),  # type: ignore[arg-type]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if entry is None:
            return 0
        return int(entry["compactions"])


# ---------------------------------------------------------------------------
# Bonus B2: Controlled deterministic memory decay (opt-in, does not alter core)
# ---------------------------------------------------------------------------


@dataclass
class DecayRecord:
    """Theo dõi trạng thái suy giảm xác định của một fact trong hồ sơ."""

    key: str
    value: str
    last_step: int
    base_strength: float = 1.0
    reinforcements: int = 0
    pinned: bool = False


def compute_decay_score(
    record: DecayRecord,
    current_step: int,
    half_life_steps: float = 10.0,
    reinforcement_bonus: float = 0.25,
) -> float:
    """Tính điểm còn lại theo hàm mũ xác định: s(t) = effective_strength * 0.5^(dt / H).

    Fact được gắn cờ `pinned=True` (ví dụ danh tính cốt lõi nếu bật bảo vệ) không bị suy giảm.
    """

    if record.pinned:
        return record.base_strength
    elapsed = max(0, current_step - record.last_step)
    if half_life_steps <= 0:
        return 0.0 if elapsed > 0 else record.base_strength
    effective_strength = record.base_strength + reinforcement_bonus * record.reinforcements
    return effective_strength * (0.5 ** (elapsed / half_life_steps))


@dataclass
class ControlledMemoryDecay:
    """Bộ quản lý memory decay có kiểm soát (Bonus B2) gắn với `UserProfileStore`.

    Cho phép thử nghiệm xác định theo bước thời gian (`step`) và tần suất nhắc lại (`reinforcements`):
    - Fact không được nhắc lại sẽ giảm điểm dần và bị loại khỏi `User.md` khi xuống dưới `min_score`.
    - Fact được nhắc lại nhiều lần sẽ được củng cố và tồn tại lâu hơn.
    - Có thể minh họa cả lợi ích (giảm phình `User.md`) lẫn rủi ro (quên fact cũ nhưng vẫn còn đúng).
    """

    store: UserProfileStore
    half_life_steps: float = 10.0
    min_score: float = 0.35
    pinned_keys: frozenset[str] = field(default_factory=frozenset)
    records: dict[str, dict[str, DecayRecord]] = field(default_factory=dict)

    def record_updates(self, user_id: str, updates: dict[str, str], step: int) -> None:
        user_records = self.records.setdefault(user_id, {})
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            existing = user_records.get(key)
            if existing and existing.value.casefold() == clean_val.casefold():
                existing.last_step = step
                existing.reinforcements += 1
            else:
                user_records[key] = DecayRecord(
                    key=key,
                    value=clean_val,
                    last_step=step,
                    base_strength=1.0,
                    reinforcements=0,
                    pinned=key in self.pinned_keys,
                )
        self.store.upsert_facts(user_id, updates)

    def prune(self, user_id: str, current_step: int) -> dict[str, float]:
        """Đánh giá decay ở `current_step`, xóa fact dưới `min_score` khỏi `User.md` và trả về các fact đã bị loại."""

        user_records = self.records.get(user_id, {})
        pruned: dict[str, float] = {}
        surviving: dict[str, str] = {}
        for key in list(user_records.keys()):
            rec = user_records[key]
            score = compute_decay_score(rec, current_step, half_life_steps=self.half_life_steps)
            if score < self.min_score:
                pruned[key] = round(score, 4)
                del user_records[key]
            else:
                surviving[key] = rec.value

        if surviving:
            self.store.write_text(user_id, _format_profile_markdown(surviving))
        elif pruned:
            self.store.write_text(user_id, "")
        return pruned
