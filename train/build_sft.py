"""Собирает обучающие диалоги для SFT в том же формате, что видит модель в сервисе.

Источники ответов на задачи train.csv: --source ref — эталоны организаторов (короче, локальный
судья ставит им 92 против 77 у учителя), --source teacher — ответы учителя (teacher_A), а где
учитель не прошёл фильтр — эталон. Новые темы всегда от учителя (teacher_B).
Подсказку «типичная ошибка темы» находит тот же поиск, что в сервисе, но без самой задачи,
поэтому модель учится на подсказке от соседней задачи, а не переписывает свой эталон.
Подсказка остаётся у 70% задач с ошибкой: остальные 30% и все новые темы учат модель
разбирать ошибку без подсказки, как на незнакомой теме.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.retrieval import ErrorRetriever  # noqa: E402
from app.tutor import build_messages, reference_answer  # noqa: E402
from train.split import HOLDOUT_TOPICS  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dialog(row: dict, answer: dict, example: dict | None) -> dict:
    messages = build_messages(row, example, mode="hint")
    target = {"diagnosis": answer["diagnosis"].strip(),
              "hint_steps": [h.strip() for h in answer["hint_steps"]],
              "check_question": answer["check_question"].strip()}
    messages.append({"role": "assistant", "content": json.dumps(target, ensure_ascii=False)})
    return {"messages": messages, "topic": row.get("topic", ""), "language": row["language"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-dir", default=str(ROOT / "data" / "teacher"))
    parser.add_argument("--out", default=str(ROOT / "data" / "sft"))
    parser.add_argument("--hint-share", type=float, default=0.7)
    parser.add_argument("--source", choices=["ref", "teacher"], default="ref")
    args = parser.parse_args()
    rnd = random.Random(13)
    teacher_dir = Path(args.teacher_dir)
    teacher_a = {} if args.source == "ref" else {
        r["id"]: r for path in sorted(teacher_dir.glob("teacher_A*.jsonl")) for r in load_jsonl(path)}
    teacher_b = load_jsonl(teacher_dir / "teacher_B.jsonl")

    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    retriever = ErrorRetriever(ROOT / "data" / "train.csv")
    samples, from_teacher, with_hint = [], 0, 0
    for row in rows:
        answer = teacher_a.get(row["id"])
        from_teacher += answer is not None
        answer = answer or reference_answer(row).to_dict()
        wrong = row["is_correct"].lower() != "true"
        example = None
        if wrong and rnd.random() < args.hint_share:
            example = retriever.lookup(row, exclude_id=row["id"])[0]
            with_hint += example is not None
        samples.append(dialog(row, answer, example))
    for rec in teacher_b:
        samples.append(dialog(rec, rec, None))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = {"sft_full.jsonl": samples,
             "sft_dev.jsonl": [s for s in samples if s["topic"] not in HOLDOUT_TOPICS]}
    for name, part in parts.items():
        rnd.shuffle(part)
        with (out / name).open("w", encoding="utf-8") as f:
            for s in part:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(name, len(part))
    print(f"ответов учителя: A {from_teacher}/{len(rows)}, B {len(teacher_b)}; с подсказкой {with_hint}")


if __name__ == "__main__":
    main()
