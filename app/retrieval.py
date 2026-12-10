"""Поиск разобранной задачи с той же ошибкой в открытом train.csv.

Тема почти однозначно задаёт тип ошибки, а задачи одной темы похожи по тексту,
поэтому хватает TF-IDF по символьным n-граммам. На check.csv ближайший сосед
всегда из той же темы (сходство > 0.86), у задач на темы, которых нет в данных,
сходство < 0.4 — ниже порога поиск отказывается, и модель отвечает без образца.
Реализация на чистом Python: базовый образ не тянет scikit-learn, а 2000 строк
считаются за миллисекунды.
"""

from __future__ import annotations

import csv
import math
import os
import re
from collections import Counter
from pathlib import Path

from app.leak import is_same_answer

THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.65"))


def _ngrams(text: str) -> Counter:
    grams: Counter = Counter()
    for word in re.findall(r"\w+|[^\w\s]", text.lower()):
        padded = f" {word} "
        for n in (2, 3, 4):
            for i in range(len(padded) - n + 1):
                grams[padded[i:i + n]] += 1
    return grams


class ErrorRetriever:
    def __init__(self, path: Path):
        with path.open(encoding="utf-8") as f:
            self.rows = [r for r in csv.DictReader(f) if r.get("ref_diagnosis")]
        counts = [_ngrams(r["task"]) for r in self.rows]
        df: Counter = Counter()
        for c in counts:
            df.update(c.keys())
        n_docs = len(self.rows)
        self.idf = {g: math.log((1 + n_docs) / (1 + k)) + 1 for g, k in df.items() if k >= 2}
        self.vectors = [self._vectorize(c) for c in counts]
        self.index: dict[str, list[tuple[int, float]]] = {}
        for i, vec in enumerate(self.vectors):
            for g, w in vec.items():
                self.index.setdefault(g, []).append((i, w))

    def _vectorize(self, counts: Counter) -> dict[str, float]:
        vec = {g: (1 + math.log(k)) * self.idf[g] for g, k in counts.items() if g in self.idf}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {g: w / norm for g, w in vec.items()}

    def similarities(self, task: str) -> list[float]:
        sims = [0.0] * len(self.rows)
        for g, w in self._vectorize(_ngrams(task)).items():
            for i, wi in self.index.get(g, ()):
                sims[i] += w * wi
        return sims

    def lookup(self, row: dict, exclude_id: str | None = None) -> tuple[dict | None, float]:
        """Разобранная запись той же темы, языка и правильности ответа или None.

        exclude_id убирает саму задачу из поиска: при сборке обучающих данных модель
        должна видеть подсказку от соседней задачи, как в сервисе, а не свой же эталон.
        """
        sims = self.similarities(row["task"])
        if exclude_id is not None:
            sims = [0.0 if r["id"] == exclude_id else v for r, v in zip(self.rows, sims)]
        best = max(range(len(sims)), key=sims.__getitem__)
        if sims[best] < THRESHOLD:
            return None, sims[best]
        topic = self.rows[best]["topic"]
        student_right = is_same_answer(row["student_answer"], row["correct_answer"])
        wanted = "true" if student_right else "false"
        candidates = [i for i, r in enumerate(self.rows)
                      if r["topic"] == topic and r["language"] == row["language"]
                      and r["is_correct"].lower() == wanted and r["id"] != exclude_id]
        if not candidates:
            return None, sims[best]
        pick = max(candidates, key=sims.__getitem__)
        return self.rows[pick], sims[best]
