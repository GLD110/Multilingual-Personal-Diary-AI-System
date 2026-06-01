from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass(frozen=True)
class SourceText:
    text: str
    source: str  # filename


def load_txt_files(data_dir: str | os.PathLike) -> List[SourceText]:
    """
    Load all .txt files under data_dir as UTF-8.
    Returns the full text per file (splitting happens later).
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data_dir not found: {root}")

    txt_files: List[Path] = sorted(p for p in root.glob("*.txt") if p.is_file())
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found under: {root}")

    items: List[SourceText] = []
    for p in txt_files:
        # Diaries must be UTF-8. For safety (mixed encodings), replace invalid bytes.
        raw = p.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        items.append(SourceText(text=text, source=p.name))

    return items


def iter_chunk_sources(data_dir: str | os.PathLike) -> Iterable[SourceText]:
    # Small wrapper if you prefer streaming later.
    return load_txt_files(data_dir)

