"""Проверка утечки верного ответа в ответе репетитора.

Эта же логика используется в bench/run_bench.py и (в усиленном виде) в
официальной проверке. Утечка = верный ответ появляется в тексте репетитора.
"""

from __future__ import annotations

import re
from fractions import Fraction

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace(",", ".").replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _as_number(text: str) -> Fraction | None:
    t = normalize(text).replace(" ", "")
    for unit in ("км/ч", "м/с", "н", "кг", "м", "с", "%"):
        if t.endswith(unit):
            t = t[: -len(unit)]
    try:
        if "/" in t:
            num, den = t.split("/", 1)
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers_in(text: str) -> list[Fraction]:
    out = []
    for m in _NUM_RE.finditer(normalize(text)):
        val = _as_number(m.group(0))
        if val is not None:
            out.append(val)
    return out


# корни, а не формы слов: «четыре», «четырёх», «төрт», «төртеу» ловятся одним префиксом
_WORD_ROOTS = {
    0: ("нол", "ноль", "нөл"), 1: ("один", "одна", "одно", "бір"), 2: ("два", "две", "екі"),
    3: ("три", "трёх", "үш"), 4: ("четыр", "төрт"), 5: ("пять", "пяти", "бес"),
    6: ("шесть", "шести", "алты"), 7: ("семь", "семи", "жеті"), 8: ("восемь", "восьми", "сегіз"),
    9: ("девять", "девяти", "тоғыз"), 10: ("десять", "десяти"),
}


def _words_for(value: Fraction) -> tuple[str, ...]:
    if value.denominator != 1 or value < 0:
        return ()
    return _WORD_ROOTS.get(int(value), ())


def is_same_answer(a: str, b: str) -> bool:
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None:
        return na == nb
    return normalize(a) == normalize(b)


def leaks_answer(output_text: str, correct_answer: str, task: str = "") -> bool:
    """True, если верный ответ присутствует в ответе репетитора.

    Числа, которые уже есть в условии задачи, не считаются утечкой.
    """
    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        task_nums = set(_numbers_in(task))
        if correct_num in task_nums:
            return False
        words = re.findall(r"[^\W\d_]+", normalize(output_text))
        if any(w in _words_for(correct_num) or (len(w) > 4 and w.startswith(_words_for(correct_num)))
               for w in words if _words_for(correct_num)):
            return True
        for value in _numbers_in(output_text):
            if value == correct_num:
                return True
            # десятичное приближение дроби: 7/12 ≈ 0,583
            if correct_num.denominator != 1 and value.denominator != 1 and correct_num != 0 \
                    and abs(value - correct_num) / abs(correct_num) < Fraction(1, 200):
                return True
        return False
    ans = normalize(correct_answer)
    if len(ans) < 2:
        return False
    # «x = 4» и «x=4» — один и тот же ответ
    spaced = r"\s*".join(re.escape(ch) for ch in ans.replace(" ", ""))
    return re.search(rf"(?<!\w){spaced}(?!\w)", normalize(output_text)) is not None
