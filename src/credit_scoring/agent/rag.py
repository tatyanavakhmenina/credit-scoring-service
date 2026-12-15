"""Поиск по документации проекта для агента: README и runbook, BM25 по кускам

Корпус - пара сотен кусков, эмбеддинги ради него потребовали бы ещё одну модель
и отдельный эндпоинт шлюза, а BM25 считается за миллисекунды и без сети
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{1,4})\s+(.+)$")
WORD = re.compile(r"[a-zа-яё0-9_]+")
MAX_CHUNK_CHARS = 1500
# Грубый стемминг обрезкой: «очередь», «очереди», «очередью» дают один токен
STEM_LEN = 6
K1, B = 1.5, 0.75


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


def tokens(text: str) -> list[str]:
    return [w[:STEM_LEN] for w in WORD.findall(text.lower().replace("ё", "е"))]


def split_markdown(source: str, text: str) -> list[Chunk]:
    """Кусок - раздел под заголовком, длинный раздел режется по абзацам"""
    chunks, path, lines = [], [], []

    def flush() -> None:
        body = "\n".join(lines).strip()
        heading = " / ".join(path)
        part = ""
        for paragraph in body.split("\n\n"):
            if part and len(part) + len(paragraph) > MAX_CHUNK_CHARS:
                chunks.append(Chunk(source, heading, part.strip()))
                part = ""
            part += paragraph + "\n\n"
        if part.strip():
            chunks.append(Chunk(source, heading, part.strip()))
        lines.clear()

    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[level - 1 :] = [m.group(2).strip()]
        else:
            lines.append(line)
    flush()
    return chunks


class DocsIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.docs = [Counter(tokens(c.heading + " " + c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_files(cls, root: Path, files: list[str]) -> "DocsIndex":
        chunks = []
        for name in files:
            path = root / name
            if path.is_file():
                chunks += split_markdown(name, path.read_text(encoding="utf-8"))
        return cls(chunks)

    def search(self, query: str, k: int = 4) -> list[tuple[float, Chunk]]:
        q = set(tokens(query))
        scored = []
        for chunk, doc, length in zip(
            self.chunks, self.docs, self.lengths, strict=True
        ):
            score = 0.0
            for t in q & doc.keys():
                tf = doc[t]
                norm = tf + K1 * (1 - B + B * length / self.avg_len)
                score += self.idf[t] * tf * (K1 + 1) / norm
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:k]
