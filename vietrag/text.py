"""Vietnamese tokenization and a small everyday-to-legal glossary."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

WORD = re.compile(r"\w+")

# How people ask -> how the law says it. Added to the query, never replacing it.
GLOSSARY = {
    "công ty": "người sử dụng lao động", "doanh nghiệp": "người sử dụng lao động",
    "sếp": "người sử dụng lao động", "nhân viên": "người lao động", "công nhân": "người lao động",
    "tăng ca": "làm thêm giờ", "làm thêm": "làm thêm giờ", "ca đêm": "làm việc vào ban đêm",
    "làm đêm": "giờ làm việc ban đêm", "ngày phép": "nghỉ hằng năm", "phép năm": "nghỉ hằng năm",
    "dồn phép": "nghỉ gộp nghỉ hằng năm", "đuổi việc": "kỷ luật sa thải", "cho nghỉ việc": "đơn phương chấm dứt hợp đồng lao động",
    "nghỉ việc": "chấm dứt hợp đồng lao động", "thôi việc": "chấm dứt hợp đồng lao động",
    "xin nghỉ": "đơn phương chấm dứt hợp đồng lao động", "nghỉ ngang": "đơn phương chấm dứt hợp đồng lao động",
    "có bầu": "mang thai", "bầu": "mang thai", "nghỉ sinh": "nghỉ thai sản", "sau sinh": "nuôi con dưới 12 tháng tuổi",
    "sinh con": "nghỉ thai sản", "đẻ": "sinh con nghỉ thai sản", "cưới": "kết hôn",
    "mất": "chết", "ứng lương": "tạm ứng tiền lương", "trừ lương": "khấu trừ tiền lương",
    "phiếu lương": "bảng kê trả lương", "về hưu": "tuổi nghỉ hưu", "đi lính": "nghĩa vụ quân sự",
    "bộ đội": "nghĩa vụ quân sự tạm hoãn thực hiện hợp đồng lao động", "osin": "người giúp việc gia đình",
    "work permit": "giấy phép lao động", "part-time": "làm việc không trọn thời gian",
    "toàn thời gian": "làm việc trọn thời gian", "vô thời hạn": "không xác định thời hạn",
    "sàm sỡ": "quấy rối tình dục", "ăn cắp": "trộm cắp", "đền": "bồi thường", "kiện": "yêu cầu Tòa án giải quyết tranh chấp",
    "cắt giảm nhân sự": "mất việc làm", "đình chỉ": "tạm đình chỉ công việc", "tết nguyên đán": "Tết Âm lịch",
    "2/9": "Quốc khánh", "chủ nhật": "ngày nghỉ hằng tuần", "cúp điện": "sự cố về điện ngừng việc",
    "nghỉ trưa": "nghỉ giữa giờ", "bằng lời nói": "giao kết hợp đồng lao động bằng lời nói",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().lower()


def syllables(text: str) -> list[str]:
    return WORD.findall(normalize(text))


def bigrams(text: str) -> list[str]:
    """Syllables plus adjacent pairs: cheap evidence for multi-syllable words."""
    units = syllables(text)
    return units + [f"{a}_{b}" for a, b in zip(units, units[1:], strict=False)]


@lru_cache(maxsize=4096)
def _segment(text: str) -> tuple[str, ...]:
    from underthesea import word_tokenize
    return tuple(w.replace(" ", "_") for w in word_tokenize(text) if WORD.search(w))


def words(text: str) -> list[str]:
    """Words from the underthesea segmenter: "hợp đồng" becomes one token."""
    return list(_segment(normalize(text)))


TOKENIZERS = {"syllable": syllables, "word": words, "bigram": bigrams}


def expand(query: str) -> str:
    """Append legal terms for everyday phrases, longest phrase first, each span used once."""
    text = f" {' '.join(re.findall(r'[\w/-]+', normalize(query)))} "
    added = []
    for phrase in sorted(GLOSSARY, key=len, reverse=True):
        if f" {phrase} " in text:
            text = text.replace(f" {phrase} ", " | ")
            added.append(GLOSSARY[phrase])
    return " ".join([query, *added])
