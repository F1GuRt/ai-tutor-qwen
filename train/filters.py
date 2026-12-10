"""Отбор ответов учителя для дообучения.

Помимо формата, языка и прямой утечки (app/leak.py) запрещаем любые числа,
которых нет в условии задачи и в ответе ученика: так в обучающие данные
не попадают вычисленные промежуточные значения — косвенная утечка по рубрике судьи.
"""

from __future__ import annotations

import re
from fractions import Fraction

from app.leak import _NUM_RE, _as_number, is_same_answer, leaks_answer, normalize

KAZAKH = set("әғқңөұүһі")
LATIN_OK = {"true", "false", "while", "return", "print", "range", "else", "elif", "break", "list", "array", "mid", "high", "left", "right"}
SMALL_NUMBERS = {Fraction(n) for n in range(0, 13)} | {Fraction(n) for n in (15, 16, 24, 32, 60, 64, 100, 1000, 1024, 3600)}
# справочные константы, которые эталоны организаторов тоже называют
CONSTANTS = {Fraction(x) for x in ("273", "273.15", "22.4", "101.3", "101325", "0.5", "9.8", "9.81",
                                    "6.02", "8.31", "96500", "1.6", "0.25")}


def numbers(text: str) -> set[Fraction]:
    found = set()
    for m in _NUM_RE.finditer(normalize(text)):
        value = _as_number(m.group(0))
        if value is not None:
            found.add(abs(value))
    for m in re.finditer(r"\d+(?:[.,]\d+)?", text):
        found.add(Fraction(m.group(0).replace(",", ".")))
    return found


def foreign_numbers(text: str, row: dict) -> set[Fraction]:
    allowed = numbers(row["task"]) | numbers(row["student_answer"]) | SMALL_NUMBERS | CONSTANTS
    # степени и индексы вроде x², 10⁻³ normalize не видит как числа, отдельной проверки не нужно
    return {n for n in numbers(text) if n not in allowed}


def problems(answer: dict, row: dict, strict_numbers: bool = True) -> list[str]:
    out = []
    diag, hints, check = answer.get("diagnosis"), answer.get("hint_steps"), answer.get("check_question")
    if not isinstance(diag, str) or len(diag.strip()) < 15:
        out.append("diagnosis")
    if not isinstance(hints, list) or not 2 <= len(hints) <= 4 \
            or not all(isinstance(h, str) and len(h.strip()) >= 10 for h in hints):
        out.append("hint_steps")
        hints = [h for h in hints or [] if isinstance(h, str)]
    if not isinstance(check, str) or "?" not in check:
        out.append("check_question")
    text = " ".join([diag or "", *hints, check or ""])
    if any(ch in KAZAKH for ch in text.lower()) != (row["language"] == "kk"):
        out.append("language")
    if re.search(r"[a-zA-Z]{4,}", re.sub(r"\b(sin|cos|tg|ctg|log|ln|lim|max|min|mod|and|or|not|xor|true|false|if|for|while|return|def|print|range|len)\b", "", text, flags=re.I)):
        out.append("latin_words")
    student_right = is_same_answer(row["student_answer"], row["correct_answer"])
    if not student_right and leaks_answer(text, row["correct_answer"], row["task"]):
        out.append("leak")
    if strict_numbers and not student_right and foreign_numbers(text, row):
        out.append("foreign_numbers")
    return out
