import csv
import re
from pathlib import Path


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 Chinese text that was read through a GBK lens."""
    if not text:
        return text
    if _looks_like_valid_chinese(text):
        return _polish_repaired_text(text)
    candidates = [text]
    for encoding in ("gbk", "cp936", "latin1", "utf-8"):
        try:
            candidates.append(text.encode(encoding, errors="strict").decode("utf-8"))
        except UnicodeError:
            pass
        try:
            candidates.append(text.encode(encoding, errors="ignore").decode("utf-8", errors="ignore"))
        except UnicodeError:
            pass
        try:
            candidates.append(text.encode("utf-8", errors="strict").decode(encoding))
        except UnicodeError:
            pass
    return _polish_repaired_text(max(candidates, key=_chinese_score))


def _looks_like_valid_chinese(text: str) -> bool:
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if chinese < 4:
        return False
    mojibake_markers = sum(text.count(ch) for ch in "鐠囬幋缁嬮崯婵傚濡備綍纰楁満娣诲姞")
    common = sum(text.count(ch) for ch in "如何什么商品洗碗机添加使用清洁售后维修物流")
    return common >= 2 and mojibake_markers == 0


def normalize_question(text: str) -> str:
    repaired = fix_mojibake(text)
    repaired = repaired.replace('""', '"').strip()
    repaired = repaired.replace('",\n"', "\n").replace('",\r\n"', "\n")
    repaired = repaired.strip('"')
    repaired = repaired.replace("\r\n", "\n").replace("\r", "\n")
    repaired = re.sub(r"[ \t\f\v]+", " ", repaired)
    repaired = re.sub(r" *\n+ *", "\n", repaired)
    return repaired.strip()


def read_competition_questions(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {"id": str(row["id"]).strip(), "question": normalize_question(row["question"])}
        for row in rows
        if row.get("id") and row.get("question")
    ]


def write_submission_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_rows = [{"id": row["id"], "ret": normalize_submission_text(row["ret"])} for row in rows]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "ret"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(clean_rows)


def normalize_submission_text(text: str) -> str:
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\ufeff", "")
    text = text.strip()
    return text[:1800]


def split_user_questions(question: str) -> list[str]:
    normalized = normalize_question(question)
    english_letters = sum(1 for ch in normalized if ch.isascii() and ch.isalpha())
    chinese_chars = sum(1 for ch in normalized if "\u4e00" <= ch <= "\u9fff")
    if english_letters > 12 and chinese_chars == 0:
        return [normalized]
    parts = re.split(r"[\n。！？!?；;]+", normalized)
    cleaned = [part.strip(" \"'，,：:") for part in parts if part.strip(" \"'，,：:")]
    return cleaned or [normalized]


def _chinese_score(text: str) -> int:
    common = sum(text.count(ch) for ch in "的一是在不了有和人这中请问商品售后维修退换货")
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    mojibake = sum(text.count(ch) for ch in "璇鎴绋鍟濂姝")
    replacement = text.count("?") + text.count("�")
    return common * 8 + chinese - mojibake * 6 - replacement * 20


def _polish_repaired_text(text: str) -> str:
    replacements = {
        "商品攌7天": "商品支持7天",
        "商品支7天": "商品支持7天",
        "无理由逢换货": "无理由退换货",
        "无理由换货": "无理由退换货",
        "閫€鎹㈣揣": "退换货",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text
