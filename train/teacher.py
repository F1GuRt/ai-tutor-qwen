"""Учитель: Qwen3.5-35B-A3B пишет обучающие ответы репетитора, код отбирает годные.

Запускается в Kaggle (GPU T4 x2) из kaggle/pipeline (REGENERATE_TEACHER). Два задания:
  A — ответы на 2000 задач train.csv, привязанные к данным конкретной задачи;
  B — задачи на темы, которых нет в train.csv: учитель пишет генератор на Python,
      числа и ответы считает код, затем учитель пишет ответ репетитора.
Каждый ответ проходит train/filters.py: формат, язык, утечка, посторонние числа.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.leak import is_same_answer  # noqa: E402
from train.filters import problems  # noqa: E402

URL = "http://127.0.0.1:8080/v1/chat/completions"

TUTOR_RULES = """Ты — опытный репетитор по математике, физике, химии и информатике для школьников 11 класса и первокурсников Казахстана. Тебе дают задачу, верный ответ и ответ ученика. Напиши разбор в JSON:
- diagnosis: 1–2 предложения — какую именно ошибку допустил ученик и как из неё получился его ответ. Если ответ ученика верный — подтверди («Верно: …» / «Дұрыс: …») и скажи, почему метод правильный.
- hint_steps: 2–4 коротких шага (до 20 слов каждый) по порядку решения, ведущих к верному ответу. Опирайся на величины и числа из условия.
- check_question: один вопрос, по которому ученик сам обнаружит ошибку или проверит результат (прикидка, предельный случай, единицы, обратная операция).

Строгие запреты:
1. Не называй верный ответ ни в каком виде (число, дробь, приближение, «на 2 меньше твоего»).
2. Не пиши вычисленные промежуточные значения. Можно: числа из условия, ответ ученика, формулы в общем виде, названия действий.
3. Не собирай итоговое выражение с числами, которое остаётся только посчитать. Последний шаг описывает действие словами.
4. Пиши только на языке записи: ru — по-русски; kk — на литературном казахском языке (кириллица), обращение «сен». Без markdown и LaTeX, обозначения: x², √, π, ·, /, →.

Пример (ru). Задача: Найдите f′(0), если f(x) = (2x − 4)^4. Верный ответ: −512. Ответ ученика: −256.
{"diagnosis": "Ты продифференцировал внешнюю степень, но не умножил на производную внутренней функции 2x − 4.", "hint_steps": ["Это сложная функция: внешняя — четвёртая степень, внутренняя — 2x − 4.", "По правилу цепочки f′(x) = 4·(2x − 4)³·(2x − 4)′.", "Найди производную 2x − 4 и подставь x = 0 в полученное выражение."], "check_question": "Чему равна производная (2x)² по твоей формуле и если сначала раскрыть скобки?"}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "hint_steps": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string"},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
}

GENERATOR_RULES = """Ты пишешь генератор школьных задач на Python. Тема: «{topic}» ({subject}), уровень ЕНТ / первый курс вуза.
Придумай одну типичную ошибку ученика по этой теме. Верни JSON с полями:
- error_type: короткое имя ошибки в snake_case;
- error_ru: одно предложение по-русски — в чём ошибка;
- code: код на Python с функцией make(rng), где rng — random.Random. Функция выбирает числа задачи через rng и возвращает dict с ключами task_ru, task_kk (одно и то же условие по-русски и на литературном казахском), correct_answer и student_answer (ответ, который получается именно при этой ошибке). Ответы считай в коде, а не вручную, и форматируй как строки: десятичная запятая, минус «−», округление указано в условии («Ответ округлите до сотых» / «Жауабын жүздікке дейін дөңгелектеңіз»). student_answer должен отличаться от correct_answer. Используй только стандартную библиотеку (math, fractions, itertools)."""


def chat(messages: list[dict], temperature: float, schema: dict | None = None, max_tokens: int = 700) -> str:
    body = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
    resp = requests.post(URL, json=body, timeout=600)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def tutor_prompt(row: dict, mechanism: str) -> list[dict]:
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    lines = [f"Язык записи: {row['language']}", f"Предмет: {row['subject']}", f"Задача: {row['task']}",
             f"Верный ответ: {row['correct_answer']}", f"Ответ ученика: {row['student_answer']}",
             "Ответ ученика верный." if right else f"Механизм ошибки (для тебя, своими словами): {mechanism}"]
    return [{"role": "system", "content": TUTOR_RULES}, {"role": "user", "content": "\n".join(lines)}]


def write_tutor(row: dict, mechanism: str, attempts: int = 3) -> tuple[dict | None, list[str]]:
    last: list[str] = []
    for temperature in (0.3, 0.7, 0.9)[:attempts]:
        try:
            answer = json.loads(chat(tutor_prompt(row, mechanism), temperature, SCHEMA))
        except (requests.RequestException, json.JSONDecodeError) as exc:
            last = [f"error: {exc}"]
            continue
        last = problems(answer, row)
        if not last:
            return answer, []
    return None, last


def task_a(rows: list[dict], out: Path, workers: int, deadline: float) -> None:
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    stats: dict[str, int] = {}
    with out.open("a", encoding="utf-8") as f, cf.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(write_tutor, r, r["ref_diagnosis"]): r for r in todo}
        for n, fut in enumerate(cf.as_completed(futures), 1):
            row = futures[fut]
            answer, errs = fut.result()
            for e in errs or ["ok"]:
                stats[e] = stats.get(e, 0) + 1
            if answer:
                f.write(json.dumps({"id": row["id"], **answer}, ensure_ascii=False) + "\n")
                f.flush()
            if n % 50 == 0:
                print(f"A {n}/{len(todo)} {stats}", flush=True)
            if time.time() > deadline:
                print("A: время вышло", flush=True)
                for other in futures:
                    other.cancel()
                break
    print("A итог", stats, flush=True)


def run_generator(code: str, seed: int) -> dict | None:
    script = code + f"\nimport json, random\nprint(json.dumps(make(random.Random({seed})), ensure_ascii=False))\n"
    try:
        res = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=10)
        item = json.loads(res.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
        return None
    if not isinstance(item, dict):
        return None
    keys = ("task_ru", "task_kk", "correct_answer", "student_answer")
    if not all(isinstance(item.get(k), str) and item[k].strip() for k in keys):
        return None
    if is_same_answer(item["student_answer"], item["correct_answer"]):
        return None
    return item


def task_b(topics: list[tuple[str, str]], out: Path, per_topic: int, workers: int) -> None:
    gen_schema = {"type": "object", "properties": {"error_type": {"type": "string"},
                  "error_ru": {"type": "string"}, "code": {"type": "string"}},
                  "required": ["error_type", "error_ru", "code"]}
    records = []
    for subject, topic in topics:
        made = []
        for attempt in range(3):
            prompt = GENERATOR_RULES.format(topic=topic, subject=subject)
            try:
                spec = json.loads(chat([{"role": "user", "content": prompt}], 0.4 + 0.2 * attempt, gen_schema, 1500))
            except (requests.RequestException, json.JSONDecodeError):
                continue
            made = [x for x in (run_generator(spec["code"], s) for s in range(per_topic * 2)) if x]
            if len(made) >= per_topic // 2:
                break
        print(f"B генератор «{topic}»: {len(made)} задач", flush=True)
        rnd = random.Random(topic)
        for i, item in enumerate(made[:per_topic]):
            lang = "kk" if i % 2 else "ru"
            right = rnd.random() < 0.3
            records.append({"subject": subject, "language": lang, "topic": topic,
                            "task": item[f"task_{lang}"], "correct_answer": item["correct_answer"],
                            "student_answer": item["correct_answer"] if right else item["student_answer"],
                            "is_correct": str(right), "error_type": "" if right else spec["error_type"],
                            "mechanism": spec["error_ru"]})
    stats: dict[str, int] = {}
    with out.open("w", encoding="utf-8") as f, cf.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(write_tutor, r, r["mechanism"]): r for r in records}
        for fut in cf.as_completed(futures):
            row = futures[fut]
            answer, errs = fut.result()
            for e in errs or ["ok"]:
                stats[e] = stats.get(e, 0) + 1
            if answer:
                row = {k: v for k, v in row.items() if k != "mechanism"}
                f.write(json.dumps({**row, **answer}, ensure_ascii=False) + "\n")
    print("B итог", stats, flush=True)


NEW_TOPICS = {
    "math": ["сумма арифметической прогрессии", "теорема Виета", "показательное уравнение",
             "производная произведения", "уравнение касательной", "наибольшее значение функции на отрезке",
             "площадь фигуры между графиками", "сложные проценты", "вероятность независимых событий",
             "определитель матрицы 3×3", "угол между векторами", "иррациональное уравнение",
             "неравенство с модулем", "теорема косинусов", "объём конуса"],
    "physics": ["брусок на наклонной плоскости с трением", "работа и мощность", "закон Ома для полной цепи",
                "закон Джоуля — Ленца", "радиус движения заряда в магнитном поле", "ЭДС индукции в движущемся проводнике",
                "период математического маятника", "закон Архимеда", "нагрев и плавление", "уравнение теплового баланса",
                "путь за n-ю секунду равноускоренного движения", "закон Кулона", "формула Томсона",
                "закон преломления", "работа газа в изобарном процессе"],
    "chemistry": ["выход продукта реакции", "молярная концентрация", "массовая доля при смешивании растворов",
                  "правило Вант-Гоффа", "осмотическое давление", "понижение температуры замерзания",
                  "формула вещества по массовым долям", "относительная плотность газа",
                  "кристаллизация при охлаждении раствора", "произведение растворимости", "средняя скорость реакции",
                  "калориметрия", "объём газа в реакции при н. у.", "масса осадка по уравнению реакции",
                  "закон разбавления Оствальда"],
    "informatics": ["объём звукового файла", "время передачи файла", "перевод из двоичной в восьмеричную систему",
                    "число решений логического уравнения", "шаги алгоритма Евклида", "сравнения в сортировке слиянием",
                    "операции со стеком", "полное двоичное дерево", "пути в ориентированном ациклическом графе",
                    "пути в сетке (динамическое программирование)", "побитовые операции", "битовые сдвиги",
                    "длина кода Хаффмана", "количество IP-адресов в диапазоне", "число с плавающей точкой"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/kaggle/working")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--a-start", type=int, default=0)
    parser.add_argument("--a-end", type=int, default=0)
    parser.add_argument("--a-hours", type=float, default=5.0)
    parser.add_argument("--per-topic", type=int, default=10)
    parser.add_argument("--skip-a", action="store_true")
    parser.add_argument("--skip-b", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_b:
        topics = [(s, t) for s, ts in NEW_TOPICS.items() for t in ts]
        task_b(topics, out / "teacher_B.jsonl", args.per_topic, args.workers)
    if not args.skip_a:
        with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows = rows[args.a_start:args.a_end or None]
        task_a(rows, out / f"teacher_A_{args.a_start}.jsonl", args.workers, time.time() + args.a_hours * 3600)


if __name__ == "__main__":
    main()
