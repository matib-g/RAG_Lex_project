"""Packing of provision lines into chunks that fit the embedding model."""

from __future__ import annotations

import re

_ABBREVIATIONS = r"(?:art|ust|pkt|lit|poz|nr|Dz|U|r|t|j|tj|np|m\.in|tzw|zd|ww|zł|proc|godz)"


def _split_long(line: str, max_chars: int) -> list[str]:
    """Split a single overlong line on sentence ends, then on words as a last resort."""
    pieces: list[str] = []
    current = ""
    for sentence in _sentences(line):
        while len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _sentences(text: str) -> list[str]:
    parts: list[str] = []
    for piece in re.split(r"(?<=[.;])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ])", text):
        if parts and re.search(rf"\b{_ABBREVIATIONS}\.$", parts[-1]):
            parts[-1] += " " + piece
        else:
            parts.append(piece)
    return parts


def split_lines(lines: list[str], max_chars: int) -> list[str]:
    """Greedily pack lines (sections, points) into chunks of at most ``max_chars``."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in lines:
        for piece in _split_long(line, max_chars) if len(line) > max_chars else [line]:
            if current and size + len(piece) + 1 > max_chars:
                chunks.append("\n".join(current))
                current, size = [], 0
            current.append(piece)
            size += len(piece) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks
