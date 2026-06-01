from typing import List

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover
    from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_splitter(chunk_size: int = 500, chunk_overlap: int = 50) -> RecursiveCharacterTextSplitter:
    """
    RecursiveCharacterTextSplitter that does NOT rely on whitespace.
    Suitable for CJK languages (Chinese/Japanese/Korean) and mixed scripts.
    """
    # Avoid using " " as a separator to ensure no space dependency.
    separators: List[str] = [
        "\n\n",
        "\n",
        "。",  # CJK period
        "！",
        "？",
        "；",
        "：",
        "…",
        "．",
        ".",  # ASCII punctuation
        "!",
        "?",
        "、",  # Japanese/Chinese comma
        "，",  # Chinese comma
        "・",  # Japanese middle dot
        "・",  # duplicate ok
        "—",  # em dash
        "–",
        "",  # fallback: single character chunks if needed
    ]
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
    )

