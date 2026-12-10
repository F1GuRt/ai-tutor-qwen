"""Делит train.csv на обучение и отложенные темы.

check.csv не показывает поведение на новых темах (все его темы есть в train),
а в закрытом наборе таких записей 20%. Поэтому 8 тем, по две на предмет,
убираются из обучения dev-модели и служат проверкой обобщения.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_TOPICS = {
    "формула Байеса", "замечательный предел",
    "фотоэффект", "формула тонкой линзы",
    "законы Фарадея", "константа равновесия",
    "дополнительный код", "кратчайший путь в графе",
}


def main() -> None:
    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    out = ROOT / "data" / "split"
    out.mkdir(exist_ok=True)
    parts = {"train_dev.csv": [r for r in rows if r["topic"] not in HOLDOUT_TOPICS],
             "holdout_topics.csv": [r for r in rows if r["topic"] in HOLDOUT_TOPICS]}
    for name, part in parts.items():
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(part)
        print(name, len(part))
    # для замеров достаточно 80 записей: по 5 на язык из каждой отложенной темы
    sample = []
    for topic in sorted(HOLDOUT_TOPICS):
        for lang in ("kk", "ru"):
            sample += [r for r in parts["holdout_topics.csv"]
                       if r["topic"] == topic and r["language"] == lang][:5]
    with (out / "holdout_eval.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sample)
    print("holdout_eval.csv", len(sample))


if __name__ == "__main__":
    main()
