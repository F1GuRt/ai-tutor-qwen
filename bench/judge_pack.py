"""Готовит ответы бенча к оценке локальным судьёй и сводит оценки.

  python -m bench.judge_pack pack  RESULTS.json CSV OUT.jsonl   — записи для судьи
  python -m bench.judge_pack score SCORES.jsonl                  — средний балл (как у официального судьи)

Судья — фронтир-модель по рубрике bench/judge_rubric.md; используется только для замеров.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def pack(results_path: str, csv_path: str, out_path: str) -> None:
    with open(csv_path, encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))["answers"]
    with open(out_path, "w", encoding="utf-8") as f:
        for item in results:
            row = rows[str(item["id"])]
            f.write(json.dumps({
                "id": item["id"], "language": row["language"], "subject": row["subject"],
                "task": row["task"], "correct_answer": row["correct_answer"],
                "student_answer": row["student_answer"], "answer": item["answer"],
            }, ensure_ascii=False) + "\n")


def score(scores_path: str) -> None:
    items = [json.loads(line) for line in Path(scores_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_lang = defaultdict(list)
    for it in items:
        by_lang[it.get("language", "?")].append(it["total"])
    print(f"записей {len(items)}, средний балл {statistics.mean(it['total'] for it in items):.1f}")
    for lang, vals in sorted(by_lang.items()):
        print(f"  {lang}: {statistics.mean(vals):.1f} ({len(vals)})")
    for part in ("diagnosis", "steps", "check"):
        print(f"  {part}: {statistics.mean(it[part] for it in items):.1f}")
    print(f"  обнулено: {sum(it['total'] == 0 for it in items)}")


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(*sys.argv[2:5])
    else:
        score(sys.argv[2])
