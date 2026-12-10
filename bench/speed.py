"""Скорость llama-server на тех же запросах, что шлёт сервис.

  python -m bench.speed --url http://127.0.0.1:8091 --limit 20 --mode fewshot

Считает время ответа, ток/с генерации, длину промпта и долю принятых токенов драфта
(если сервер запущен со спекулятивной генерацией). Ответы сохраняет, чтобы сверить,
что ускорение не меняет текст.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import requests

from app.retrieval import ErrorRetriever
from app.tutor import ANSWER_SCHEMA, ROOT, build_messages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8091")
    parser.add_argument("--csv", default=str(ROOT / "data" / "check.csv"))
    parser.add_argument("--retrieval-csv", default=str(ROOT / "data" / "train.csv"))
    parser.add_argument("--mode", default="fewshot", choices=["fewshot", "hint"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--no-grammar", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:args.limit]
    retriever = ErrorRetriever(Path(args.retrieval_csv))
    session = requests.Session()
    records = []
    for row in rows:
        example = retriever.lookup(row)[0]
        body = {
            "messages": build_messages(row, example, args.mode),
            "temperature": 0, "seed": 7, "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if not args.no_grammar:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        started = time.perf_counter()
        resp = session.post(args.url + "/v1/chat/completions", json=body, timeout=120)
        resp.raise_for_status()
        wall = time.perf_counter() - started
        payload = resp.json()
        timings = payload.get("timings", {})
        records.append({
            "id": row["id"], "wall": wall,
            "prompt_n": timings.get("prompt_n", 0), "predicted_n": timings.get("predicted_n", 0),
            "prompt_ms": timings.get("prompt_ms", 0), "predicted_ms": timings.get("predicted_ms", 0),
            "draft_n": timings.get("draft_n", 0), "draft_accepted": timings.get("draft_n_accepted", 0),
            "text": payload["choices"][0]["message"]["content"],
        })
        print(f"{row['id']}: {wall:.2f} с, промпт {records[-1]['prompt_n']}, ответ {records[-1]['predicted_n']}", flush=True)

    gen_tokens = sum(r["predicted_n"] for r in records)
    gen_seconds = sum(r["predicted_ms"] for r in records) / 1000
    prompt_tokens = sum(r["prompt_n"] for r in records)
    prompt_seconds = sum(r["prompt_ms"] for r in records) / 1000
    print(f"\nзаписей {len(records)}; среднее {statistics.mean(r['wall'] for r in records):.2f} с, "
          f"медиана {statistics.median(r['wall'] for r in records):.2f} с, макс {max(r['wall'] for r in records):.2f} с")
    print(f"генерация {gen_tokens / gen_seconds:.1f} ток/с; промпт {prompt_tokens / max(prompt_seconds, 1e-9):.0f} ток/с, "
          f"в среднем {prompt_tokens / len(records):.0f} ток.; ответ в среднем {gen_tokens / len(records):.0f} ток.")
    drafted = sum(r["draft_n"] for r in records)
    if drafted:
        print(f"драфт: принято {sum(r['draft_accepted'] for r in records) / drafted:.0%} из {drafted}")
    if args.out:
        Path(args.out).write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
