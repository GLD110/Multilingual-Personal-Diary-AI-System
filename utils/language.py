import re
from typing import Dict

from langdetect import LangDetectException, detect


_SUPPORTED = {"zh", "ja", "ko", "ru", "en"}


def _script_scores(text: str) -> Dict[str, int]:
    """
    Lightweight script-based scoring to handle short/mixed-language chunks.
    """
    # Rough counts by script blocks (covers the main writing systems requested).
    zh = len(re.findall(r"[\u4E00-\u9FFF]", text))
    ja = len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF]", text))
    ko = len(re.findall(r"[\uAC00-\uD7AF]", text))
    ru = len(re.findall(r"[\u0400-\u04FF]", text))
    en = len(re.findall(r"[A-Za-z]", text))
    return {"zh": zh, "ja": ja, "ko": ko, "ru": ru, "en": en}


def _heuristic_detect(text: str) -> str:
    scores = _script_scores(text)
    best_lang = max(scores, key=lambda k: scores[k])
    # If nothing matches, fall back to English.
    if scores[best_lang] == 0:
        return "en"
    return best_lang


def _map_langdetect(lang: str) -> str:
    # langdetect returns things like "zh-cn", "zh-tw", "en", "ru", etc.
    if lang.startswith("zh"):
        return "zh"
    if lang in {"ja", "ko", "ru", "en"}:
        return lang
    return ""


def detect_language(text: str) -> str:
    """
    Detect one of: "zh", "ja", "ko", "ru", "en".
    Designed to not break on mixed-language or short diary chunks.
    """
    t = (text or "").strip()
    if not t:
        return "en"

    heuristic_lang = _heuristic_detect(t)
    scores = _script_scores(t)
    max_lang = max(scores, key=lambda k: scores[k])
    max_score = scores[max_lang]
    other_score = sum(v for k, v in scores.items() if k != max_lang)

    # If scripts are clearly dominated by one language, trust heuristics.
    if max_score > 0 and (max_score >= 20 or (max_score >= 3 and max_score > other_score / 2)):
        return max_lang

    # Otherwise, try langdetect (it can be better on mixed punctuation/words),
    # but it can fail on short strings.
    try:
        lang = detect(t)
        mapped = _map_langdetect(lang)
        if mapped in _SUPPORTED:
            return mapped
    except LangDetectException:
        pass

    return heuristic_lang

