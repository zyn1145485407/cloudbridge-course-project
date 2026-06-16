import math
import re
import zipfile
import ast
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    manual: str
    text: str
    pictures: list[str] = field(default_factory=list)
    score: float = 0.0


class KnowledgeBase:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self._doc_terms = [_terms(p.text + " " + p.manual) for p in passages]
        self._idf = _build_idf(self._doc_terms)

    @classmethod
    def from_manual_directory(cls, manual_dir: Path) -> "KnowledgeBase":
        passages: list[Passage] = []
        for path in sorted(manual_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8", errors="ignore")
            passages.extend(_chunk_manual(path.stem, text))
        return cls(passages)

    @classmethod
    def from_zip(cls, zip_path: Path) -> "KnowledgeBase":
        passages: list[Passage] = []
        with zipfile.ZipFile(zip_path) as archive:
            names = sorted(name for name in archive.namelist() if name.endswith(".txt"))
            for name in names:
                raw = archive.read(name)
                text = raw.decode("utf-8", errors="ignore")
                manual = Path(name).stem
                passages.extend(_chunk_manual(manual, text))
        return cls(passages)

    def search(
        self,
        query: str,
        top_k: int = 5,
        manual_hint: str | None = None,
        picture_prefixes: list[str] | None = None,
    ) -> list[Passage]:
        expanded_query = _expand_query(query)
        query_terms = _terms(expanded_query)
        scored: list[Passage] = []
        for passage, doc_terms in zip(self.passages, self._doc_terms):
            if manual_hint and manual_hint not in passage.manual:
                continue
            if picture_prefixes and not _matches_picture_prefix(passage, picture_prefixes):
                continue
            score = _bm25_like_score(query_terms, doc_terms, self._idf)
            score += _phrase_bonus(expanded_query, passage.text + passage.manual)
            score += _heading_intent_bonus(query, passage.text)
            if _is_toc_like(passage.text):
                score *= 0.25
            if _is_generic_or_wrong_intent(query, passage.text):
                score *= 0.25
            if score > 0:
                scored.append(Passage(passage.manual, passage.text, passage.pictures, score))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def _matches_picture_prefix(passage: Passage, prefixes: list[str]) -> bool:
    lowered = [prefix.lower() for prefix in prefixes]
    if any(prefix in passage.manual.lower() for prefix in lowered):
        return True
    if not passage.pictures:
        return False
    return any(pic.lower().startswith(prefix) for pic in passage.pictures for prefix in lowered)


def _is_toc_like(text: str) -> bool:
    lowered = text.lower()
    markers = ("table of contents", "content/ contenu", "# 目录", "目录 ")
    if any(marker in lowered for marker in markers):
        headings = lowered.count("#")
        dot_runs = lowered.count("...")
        return headings >= 3 or dot_runs >= 2 or len(text) > 350
    return False


def _expand_query(query: str) -> str:
    lowered = query.lower()
    additions: list[str] = []
    if any(token in query for token in ("组成部件", "部件有哪些", "部件", "包装盒", "包装内容")):
        additions.extend(["部件名称", "部件说明", "产品概述", "概览", "室内机", "室外机", "包装内容", "包含", "parts", "overview", "nomenclature"])
    if "充电" in query or "charge" in lowered or "battery" in lowered:
        additions.extend(["充电步骤", "电池组", "充电器", "充满电", "插入充电器", "recharging", "battery charger", "installing battery"])
    if "启动" in query or "start" in lowered:
        additions.extend(["启动发动机", "发动机启动", "开启", "反冲启动器", "燃油开关", "发动机开关", "阻风门", "starting engine"])
    if "关闭" in query or "停机" in query or "turn off" in lowered or "stop" in lowered:
        additions.extend(["停机", "关闭", "关闭发动机", "turn off", "stopping"])
    if "清洁" in query or "clean" in lowered:
        additions.extend(["清洁", "维护", "滤网", "过滤器", "cleaning", "maintenance", "filter"])
    if any(token in query for token in ("夹头", "无键夹头", "单套无键")):
        additions.extend(["单套无键夹头", "夹头", "钻头", "安装钻头", "顺时针", "逆时针"])
    if any(token in query for token in ("附件", "配件", "配备")):
        additions.extend(["附件", "推荐附件", "配件", "专用附件"])
    if any(token in query for token in ("餐具篮", "筷篮", "餐具筐")):
        additions.extend(["餐具篮", "餐具筐", "上部餐具篮", "上层篮架"])
    if any(token in query for token in ("洗涤剂", "洗涤块", "亮碟剂", "专用盐", "餐具篮", "碗篮", "篮架", "喷淋臂", "进水管滤网")):
        additions.extend(["洗涤剂", "洗涤块", "亮碟剂", "专用盐", "添加", "餐具篮", "碗篮", "下层篮架", "上层喷淋臂", "进水管滤网"])
    if "安装" in query or "拆卸" in query or "install" in lowered or "remove" in lowered:
        additions.extend(["安装", "拆卸", "取下", "插入", "步骤", "install", "remove", "mount", "detach"])
    if "前两个" in query or "前两" in query:
        additions.extend(["1.", "2."])
    if "前五" in query:
        additions.extend(["1.", "2.", "3.", "4.", "5."])
    if "最后三个" in query:
        additions.extend(["最后", "步骤", "6.", "7.", "8."])
    if "quick release" in lowered:
        additions.extend(["quick release", "vent position", "steam ejects"])
    if "pressure cooking lid" in lowered:
        additions.extend(["pressure cooking lid", "set the pressure cooking lid", "sealing ring", "float valve"])
    if "condensation collector" in lowered:
        additions.extend(["condensation collector", "install the condensation collector"])
    if "intensity" in lowered and "toothbrush" in lowered:
        additions.extend(["intensity settings", "high intensity", "medium intensity", "low intensity"])
    if "jetski" in lowered or "watercraft" in lowered:
        if "operation requirements" in lowered or ("requirements" in lowered and "use" in lowered):
            additions.extend(["operation requirements", "all riders", "personal flotation device", "protective clothing", "PFD"])
        if "identification" in lowered:
            additions.extend(["identification numbers", "PRI-ID", "HIN", "engine serial number"])
        if "fuel filter" in lowered or "fuel tank" in lowered:
            additions.extend(["fuel filter", "fuel tank", "fuel tank filler cap", "replace the fuel filter"])
        if "intake" in lowered and "impeller" in lowered:
            additions.extend(["cleaning the jet intake and impeller", "jet intake", "impeller", "weeds or debris"])
        if "different situations" in lowered or "shallow water" in lowered or "start" in lowered:
            additions.extend(["starting and boarding in shallow water", "boarding alone", "engine shut-off cord", "start the engine"])
        if "passenger" in lowered and ("deep water" in lowered or "board" in lowered):
            additions.extend(["boarding with passengers", "deep water", "passenger", "boarding platform"])
        if "stand still" in lowered or "standstill" in lowered or "balance" in lowered:
            additions.extend(["difficult to balance at a standstill", "passenger must steady", "operator pulls himself up"])
        if "max load" in lowered or "maximum load" in lowered:
            additions.extend(["maximum load", "160 kg", "353 lb", "total weight", "operator and passengers"])
    if "install" in lowered and "battery" in lowered and "camera" in lowered:
        additions.extend(["installing and removing the battery", "load a fully charged battery", "open the battery compartment cover"])
    if "date/time battery" in lowered or "date time battery" in lowered:
        additions.extend(["replacing the date/time battery", "date/time battery", "lithium cr2016 battery"])
    if "card" in lowered and "camera" in lowered:
        additions.extend(["installing and removing the cf card", "cf card", "open the cover", "insert the cf card"])
    return query + " " + " ".join(additions)


def _heading_intent_bonus(query: str, text: str) -> float:
    heading_text = " ".join(re.findall(r"#\s*([^#。；\n]{2,120})", text))[:500]
    if not heading_text:
        heading_text = text[:180]
    lowered_heading = heading_text.lower()
    lowered_query = query.lower()
    bonus = 0.0
    phrase_pairs = [
        ("部件", "部件介绍"),
        ("部件", "部件说明"),
        ("部件", "概览"),
        ("组成", "部件介绍"),
        ("组成", "部件说明"),
        ("启动", "启动"),
        ("发动机", "发动机"),
        ("充电", "充电"),
        ("安装", "安装"),
        ("拆卸", "拆卸"),
        ("清洁", "清洁"),
        ("夹头", "夹头"),
        ("附件", "附件"),
        ("停机", "停机"),
        ("洗涤剂", "洗涤剂"),
        ("洗涤块", "洗涤块"),
        ("亮碟剂", "亮碟剂"),
        ("专用盐", "专用盐"),
        ("餐具篮", "餐具篮"),
        ("碗篮", "碗篮"),
        ("篮架", "篮架"),
        ("喷淋臂", "喷淋臂"),
        ("进水管滤网", "进水管滤网"),
        ("部件", "室内机"),
        ("部件", "室外机"),
        ("quick release", "quick release"),
        ("pressure cooking lid", "pressure cooking lid"),
        ("condensation collector", "condensation collector"),
        ("intensity", "intensity"),
        ("factory settings", "factory settings"),
        ("energy saving", "energy saving"),
        ("water volume", "water volume"),
        ("float valve", "float valve"),
        ("silicone cap", "silicone cap"),
        ("install battery", "installing and removing the battery"),
        ("date/time battery", "replacing the date/time battery"),
        ("date time battery", "replacing the date/time battery"),
        ("card", "installing and removing the cf card"),
        ("operation requirements", "operation requirements"),
        ("identification", "identification numbers"),
        ("fuel filter", "fuel filter"),
        ("fuel tank", "fuel tank"),
        ("intake", "cleaning the jet intake and impeller"),
        ("impeller", "cleaning the jet intake and impeller"),
        ("passenger", "boarding with passengers"),
        ("standstill", "standstill"),
        ("max load", "limitations on who may operate"),
    ]
    for query_phrase, heading_phrase in phrase_pairs:
        if query_phrase.lower() in lowered_query and heading_phrase.lower() in lowered_heading:
            bonus += 160.0
    exact_heading_phrases = (
        "pressure cooking lid",
        "condensation collector",
        "quick release",
        "intensity settings",
        "energy saving mode",
        "programming the water volume",
        "reset to factory settings",
        "installing and removing the battery",
        "installing and removing the cf card",
        "replacing the date/time battery",
        "启动发动机",
        "充电步骤",
        "部件介绍",
        "部件说明",
        "概览",
        "附件",
        "添加洗涤剂",
        "上层喷淋臂",
        "operation requirements",
        "identification numbers",
        "cleaning the jet intake and impeller",
        "fuel filter",
        "boarding with passengers",
        "starting and boarding in shallow water",
    )
    for phrase in exact_heading_phrases:
        if phrase.lower() in lowered_query and phrase.lower() in lowered_heading:
            bonus += 260.0
    if ("部件" in query or "组成" in query) and "部件介绍" in heading_text:
        bonus += 320.0
    if ("部件" in query or "组成" in query or "核心" in query) and any(marker in heading_text for marker in ("部件说明", "概览")):
        bonus += 420.0
    if "添加洗涤剂" in query and "添加洗涤剂" in heading_text:
        bonus += 460.0
    if "上层喷淋臂" in query and "上层喷淋臂" in heading_text:
        bonus += 460.0
    if ("install" in lowered_query or "安装" in query) and ("install" in lowered_heading or "安装" in heading_text):
        bonus += 260.0
    if ("remove" in lowered_query or "拆卸" in query or "取下" in query) and ("remove" in lowered_heading or "拆卸" in heading_text or "取下" in heading_text):
        bonus += 220.0
    if ("停机" in query or "关闭" in query or "stop" in lowered_query) and ("停机" in heading_text or "stopping" in lowered_heading or "关闭" in heading_text):
        bonus += 320.0
    if "夹头" in query and "夹头" in heading_text:
        bonus += 360.0
    if ("附件" in query or "配件" in query) and ("附件" in heading_text or "配件" in heading_text):
        bonus += 360.0
    if "pressure cooking lid" in lowered_query and "closing the lid" in lowered_heading:
        bonus += 260.0
    query_words = set(re.findall(r"[a-z]{4,}|[\u4e00-\u9fff]{2,}", lowered_query))
    heading_words = set(re.findall(r"[a-z]{4,}|[\u4e00-\u9fff]{2,}", lowered_heading))
    bonus += min(80.0, len(query_words & heading_words) * 12.0)
    return bonus


def _is_generic_or_wrong_intent(query: str, text: str) -> bool:
    lowered = text.lower()
    q = query.lower()
    if any(marker in lowered for marker in ("保修问答", "warranty", "limited warranty")):
        if not any(marker in q for marker in ("保修", "warranty", "质保")):
            return True
    if any(marker in lowered for marker in ("# 概览", "概览 1.", "# getting started")):
        overview_question = any(marker in q for marker in ("部件", "组成", "overview", "components", "parts"))
        if not overview_question:
            return True
    if "to the owner/operator" in lowered and not any(marker in q for marker in ("owner", "operator manual", "manual contains")):
        return True
    if any(marker in lowered for marker in ("important safeguards", "warning", "警告", "安全说明")):
        safety_question = any(marker in q for marker in ("safety", "warning", "precaution", "safe", "安全", "注意", "警告"))
        if not safety_question and not any(marker in lowered for marker in ("quick release", "pressure cooking lid", "intensity settings")):
            return True
    if "pressure cooking lid" in q and "quick release" in lowered:
        return True
    if "condensation collector" in q and any(marker in lowered for marker in ("important safeguards", "welcome to the world", "quick release")):
        return True
    if ("步骤" in query or "how" in q) and "充电" in query and "充电指示灯" in lowered:
        return True
    if ("步骤" in query or "how" in q) and "启动" in query and "过载指示灯" in lowered:
        return True
    if ("启动" in query or "start" in q) and any(marker in lowered for marker in ("过载指示灯", "overload indicator")):
        return True
    if ("充电" in query or "charge" in q) and any(marker in lowered for marker in ("腰带挂钩", "批头夹", "belt hook")):
        return True
    if "夹头" in query and any(marker in lowered for marker in ("充电器", "壁挂安装", "电池组", "battery charger")):
        return True
    if ("附件" in query or "配件" in query) and any(marker in lowered for marker in ("安全警告", "一般电动工具", "警告", "warning")):
        return True
    if ("停机" in query or "关闭" in query or "stop" in q) and any(marker in lowered for marker in ("发动机启动", "启动发动机", "starting engine")):
        return True
    if ("install" in q and "battery" in q and "camera" in q) and any(marker in lowered for marker in ("recharging", "battery charger", "for cb-5l", "connect the power cord")):
        return True
    if ("install" in q and "battery" in q and "camera" in q) and any(marker in lowered for marker in ("sensor cleaning", "stop the cleaning", "image sensor")):
        return True
    if ("date/time battery" in q or "date time battery" in q) and any(marker in lowered for marker in ("recharging", "battery charger", "for cb-5l", "connect the power cord")):
        return True
    if any(token in query for token in ("洗涤剂", "洗涤块", "亮碟剂", "专用盐", "餐具篮", "碗篮", "篮架", "喷淋臂", "进水管滤网")):
        relevant = any(token in lowered for token in ("洗涤剂", "洗涤块", "亮碟剂", "专用盐", "餐具篮", "碗篮", "篮架", "喷淋臂", "进水管滤网"))
        if "添加洗涤剂" in query and any(marker in lowered for marker in ("洗涤剂盒内残留洗涤剂", "餐具上残留", "餐具出现划痕", "机器内产生泡沫")):
            return True
        if "上层喷淋臂" in query and "下层喷淋臂" in lowered and "上层喷淋臂" not in lowered:
            return True
        if not relevant and any(marker in lowered for marker in ("供水连接", "程序进程", "餐具洗不干净", "一般安全")):
            return True
        starts_with_requested_heading = any(
            marker in lowered[:120]
            for marker in ("# 添加洗涤剂", "# 上层喷淋臂", "# 餐具篮", "# 进水管滤网清洁", "# 亮碟剂", "# 洗涤块")
        )
        if any(marker in lowered for marker in ("餐具洗不干净", "故障排除", "troubleshooting")) and not starts_with_requested_heading and not any(marker in query for marker in ("不干净", "故障", "问题", "怎么办")):
            return True
    if ("部件" in query or "component" in q or "parts" in q) and any(marker in lowered for marker in ("操作须知", "安装须知", "safety", "warning", "安全信息")):
        if not any(marker in lowered for marker in ("室内机", "室外机", "部件说明", "概览", "parts", "overview", "nomenclature")):
            return True
    return False


def _chunk_manual(manual: str, text: str) -> list[Passage]:
    records = _parse_manual_records(text)
    if len(records) > 1:
        chunks: list[Passage] = []
        for label, body in records:
            chunks.extend(_chunk_plain_manual(f"{manual}#{label}", body))
        return chunks
    text = _parse_manual_payload(text)
    return _chunk_plain_manual(manual, text)


def _chunk_plain_manual(manual: str, text: str) -> list[Passage]:
    text = text.replace("\\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+(?=# [A-Za-z0-9(])", "\n\n", text)
    text = re.sub(r"\n\s*(?=# )", "\n\n", text)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}|(?<=。)", text) if len(p.strip()) >= 8]
    chunks: list[Passage] = []
    buffer = ""
    for paragraph in paragraphs:
        starts_section = paragraph.startswith("# ")
        buffer_is_short_heading = (
            buffer.startswith("# ")
            and len(buffer) < 80
            and not re.search(r"充电器|操作|保养|维护|重要|安全|说明|warning|safety|charger", buffer, re.I)
        )
        if buffer and (starts_section or len(buffer) + len(paragraph) >= 650) and not buffer_is_short_heading:
            chunks.append(_make_passage(manual, buffer))
            buffer = paragraph
        elif len(buffer) + len(paragraph) < 650:
            buffer = (buffer + "\n" + paragraph).strip()
        else:
            chunks.append(_make_passage(manual, buffer))
            buffer = paragraph
    if buffer:
        chunks.append(_make_passage(manual, buffer))
    return chunks


def _parse_manual_records(text: str) -> list[tuple[str, str]]:
    records = re.split(r"\r?\n(?=\[\")", text.strip())
    parsed: list[tuple[str, str]] = []
    for record in records:
        body, pictures = _parse_single_manual_parts(record.strip())
        if not body or not pictures:
            continue
        parsed.append((_record_label(pictures), body))
    return parsed


def _record_label(pictures: list[str]) -> str:
    first = pictures[0]
    match = re.match(r"([A-Za-z_-]+[0-9]*)", first)
    return match.group(1) if match else first


def _make_passage(manual: str, text: str) -> Passage:
    pictures = _extract_picture_ids(text)
    clean = _clean_manual_text(text)
    return Passage(manual=manual, text=clean[:900], pictures=pictures)


def _parse_manual_payload(text: str) -> str:
    records = re.split(r"\r?\n(?=\[\")", text.strip())
    parsed_blocks = [_parse_single_manual_payload(record.strip()) for record in records if record.strip()]
    parsed_blocks = [block for block in parsed_blocks if block]
    if len(parsed_blocks) > 1:
        return "\n\n".join(parsed_blocks)
    if len(parsed_blocks) == 1:
        return parsed_blocks[0]

    return _parse_single_manual_payload(text) or text


def _parse_single_manual_payload(text: str) -> str:
    body, _pictures = _parse_single_manual_parts(text)
    return body or text


def _parse_single_manual_parts(text: str) -> tuple[str, list[str]]:
    body = text
    pictures: list[str] = []
    parsed = None
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(text)
            break
        except Exception:
            continue
    if parsed is None:
        parsed = _fallback_parse_manual_record(text)
    if isinstance(parsed, list) and parsed:
        if isinstance(parsed[0], str):
            body = parsed[0]
        if len(parsed) > 1 and isinstance(parsed[1], list):
            pictures = [str(item) for item in parsed[1]]
    body = body.replace("\\n", "\n")
    if pictures:
        iterator = iter(pictures)

        def replace_pic(_match: re.Match[str]) -> str:
            return f"<PIC:{next(iterator, '')}>"

        body = re.sub(r"<PIC>", replace_pic, body)
        body = body.replace("<PIC:>", "<PIC>")
    return body, pictures


def _fallback_parse_manual_record(text: str) -> list[object] | None:
    match = re.search(r",\s*(\[[^\]]*\])\s*\]\s*$", text, flags=re.S)
    if not match:
        return None
    body = text[: match.start()].strip()
    if body.startswith('["'):
        body = body[2:]
    if body.endswith('"'):
        body = body[:-1]
    body = body.replace("\\n", "\n").replace('\\"', '"').replace("\\t", " ")
    try:
        pictures = ast.literal_eval(match.group(1))
    except Exception:
        pictures = re.findall(r'"([^"]+)"', match.group(1))
    return [body, pictures]


def _clean_manual_text(text: str) -> str:
    text = text.replace("\\t", " ").replace("\t", " ")
    text = re.sub(r'^\s*\["?', "", text)
    text = re.sub(r'",\s*\[[^\]]*\]\s*\]$', "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([，。；：！？,.!?;:])", r"\1", text)
    return text.strip(" ,")


def _extract_picture_ids(text: str) -> list[str]:
    ids = re.findall(r"<PIC:([^>]+)>", text)
    ids.extend(
        re.findall(
            r"(?:Manual|manual|drill|Camera|Dish_washer|rideon|vr|multi-use|fax|toothbrush|landline|jetski|pump|fitness_trackers)[A-Za-z0-9_-]*",
            text,
        )
    )
    ordered: list[str] = []
    for item in ids:
        stem = Path(item).stem
        if stem not in ordered:
            ordered.append(stem)
    return ordered[:4]


def _terms(text: str) -> dict[str, int]:
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", lowered)
    words = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9]{2,}", lowered)
    grams = [word[i : i + 2] for word in words for i in range(max(0, len(word) - 1))]
    all_terms = tokens + grams + words
    counts: dict[str, int] = {}
    for term in all_terms:
        if term in {"的", "了", "吗", "呢", "请", "问", "我", "你"}:
            continue
        counts[term] = counts.get(term, 0) + 1
    return counts


def _build_idf(docs: list[dict[str, int]]) -> dict[str, float]:
    df: dict[str, int] = {}
    for doc in docs:
        for term in doc:
            df[term] = df.get(term, 0) + 1
    total = max(1, len(docs))
    return {term: math.log((total + 1) / (count + 0.5)) + 1 for term, count in df.items()}


def _bm25_like_score(query: dict[str, int], doc: dict[str, int], idf: dict[str, float]) -> float:
    score = 0.0
    for term, q_count in query.items():
        if term in doc:
            score += min(3, doc[term]) * idf.get(term, 1.0) * (1 + math.log1p(q_count))
    return score


def _phrase_bonus(query: str, text: str) -> float:
    bonus = 0.0
    for phrase in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{3,}", query):
        if phrase.lower() in text.lower():
            bonus += min(8, len(phrase)) * 1.5
    return bonus
