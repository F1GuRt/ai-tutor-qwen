#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# один слот: системный промпт у всех запросов общий и берётся из кеша, а не читается заново.
# ngram-mod угадывает продолжение по уже написанному тексту: ответы те же (декодирование жадное),
# на check.csv среднее время 7.7 → 6.5 с
FAST_ARGS="${LLAMA_FAST_ARGS:--np 1 -fa on --spec-type ngram-mod}"

start_llama() {
  # shellcheck disable=SC2086
  "${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
    -t "${LLAMA_THREADS}" -c 4096 $1 ${LLAMA_EXTRA_ARGS:-} --log-disable &
  LLAMA_PID=$!
}

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд). Если базовый образ обновят
# и llama.cpp не примет флаги ускорения, сервер сразу упадёт — тогда запускаем его без них
start_llama "${FAST_ARGS}"
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  if ! kill -0 "${LLAMA_PID}" 2>/dev/null && [ -n "${FAST_ARGS}" ]; then
    echo "llama-server не принял '${FAST_ARGS}', запускаю без ускорения" >&2
    FAST_ARGS=""
    start_llama "-np 1"
  fi
  sleep 1
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
