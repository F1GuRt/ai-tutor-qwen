"""ИИ-репетитор: поиск похожей ошибки -> промпт -> модель -> страж утечек -> JSON.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from app.plans import new_topic_plan
from app.retrieval import THRESHOLD, ErrorRetriever

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").strip()
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
KAZAKH_LETTERS = set("әғқңөұүһі")
# на незнакомой теме Qwen иногда срывается в китайский или японский посреди фразы
ANSWER_BUDGET_S = 25.0
MIN_RETRY_S = 8.0
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")

# Грамматика llama.cpp гарантирует разбираемый JSON и 2–4 шага: битый формат — 0 за запись.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "hint_steps": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string"},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}

FALLBACK = {
    "ru": {
        "wrong": "В решении есть ошибка: проверь, какую формулу или правило ты применил на ключевом шаге.",
        "right": "Верно: ты правильно применил нужное правило и довёл вычисления до конца.",
        "hints": ["Перечитай условие и выпиши, что дано и что нужно найти.",
                  "Запиши формулу или правило, которое связывает данные величины.",
                  "Подставь данные из условия и аккуратно проверь каждое действие."],
        "check": "Совпадёт ли твой ответ с прикидкой по порядку величины и по единицам измерения?",
    },
    "kk": {
        "wrong": "Шешуде қате бар: негізгі қадамда қандай формуланы немесе ережені қолданғаныңды тексер.",
        "right": "Дұрыс: сен қажетті ережені дұрыс қолданып, есептеуді соңына дейін жеткіздің.",
        "hints": ["Шартты қайта оқып, не берілгенін және нені табу керектігін жаз.",
                  "Берілген шамаларды байланыстыратын формуланы немесе ережені жаз.",
                  "Шарттағы мәндерді қойып, әр амалды мұқият тексер."],
        "check": "Жауабың шамасы мен өлшем бірлігі бойынша болжамға сәйкес келе ме?",
    },
}


MAX_TASK_CHARS = 1200


def normalize_language(value) -> str:
    code = str(value or "").strip().lower()
    return "kk" if code.startswith(("kk", "kz", "kaz", "қаз")) else "ru"


def clip_task(task: str) -> str:
    """Длинное условие съедает бюджет времени на префилл: на 5000 символах ответ шёл почти 25 с."""
    if len(task) <= MAX_TASK_CHARS:
        return task
    head = MAX_TASK_CHARS * 2 // 3
    return f"{task[:head]} … {task[-(MAX_TASK_CHARS - head):]}"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {clip_task(row['task'])}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def hinted_message(row: dict, error_hint: str | None) -> str:
    """Запрос для дообученной модели: сравнение ответов делает код, а не 0.8B-модель.

    Образец целиком стоит ~200 токенов префилла (на CPU это секунды), поэтому
    из найденной записи берётся только диагноз типичной ошибки темы.
    """
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    lines = [user_message(row), "Ответ ученика верный." if right else "Ответ ученика неверный."]
    if error_hint and not right:
        lines.append(f"Типичная ошибка в этой теме: {error_hint}")
    return "\n".join(lines)


def reference_answer(row: dict) -> TutorAnswer:
    return TutorAnswer(row["ref_diagnosis"].strip(),
                       # разделитель шагов — « | »; без пробелов это модуль: |z|, |ΔH|
                       [s.strip() for s in re.split(r"\s\|\s", row["ref_hints"]) if s.strip()],
                       row["ref_check"].strip())


def build_messages(row: dict, example: dict | None, mode: str = "fewshot") -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if mode == "hint":
        hint = example["ref_diagnosis"].strip() if example is not None else None
        messages.append({"role": "user", "content": hinted_message(row, hint)})
        return messages
    if example is not None:
        messages.append({"role": "user", "content": user_message(example)})
        messages.append({"role": "assistant",
                         "content": json.dumps(reference_answer(example).to_dict(), ensure_ascii=False)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    hints = [str(h).strip() for h in hints if h is not None and str(h).strip()]
    return TutorAnswer(data["diagnosis"].strip(), hints, str(data.get("check_question") or "").strip())


def language_ok(ans: TutorAnswer, language: str) -> bool:
    text = ans.text().lower()
    return not CJK.search(text) and any(ch in KAZAKH_LETTERS for ch in text) == (language == "kk")


def leaking_parts(ans: TutorAnswer, row: dict) -> bool:
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return False
    return leaks_answer(ans.text(), row["correct_answer"], row["task"])


def sanitize(ans: TutorAnswer, row: dict, example: dict | None) -> TutorAnswer:
    """Последний рубеж: убрать фразы с ответом и дополнить до валидного формата.

    Пустой диагноз или меньше двух шагов — это 0 за запись, поэтому дыры
    закрываются образцом из поиска, а без него — нейтральными фразами на языке записи.
    """
    lang = "kk" if row["language"] == "kk" else "ru"
    student_right = is_same_answer(row["student_answer"], row["correct_answer"])
    correct, task = row["correct_answer"], row["task"]

    def clean(text: str) -> str:
        if student_right or not leaks_answer(text, correct, task):
            return text
        return ""

    spare = reference_answer(example) if example is not None else None
    diagnosis = clean(ans.diagnosis) or (spare.diagnosis if spare else "") \
        or FALLBACK[lang]["right" if student_right else "wrong"]
    hints = [h for h in (clean(h) for h in ans.hint_steps) if h][:4]
    for extra in (spare.hint_steps if spare else []) + FALLBACK[lang]["hints"]:
        if len(hints) >= 2:
            break
        if extra not in hints:
            hints.append(extra)
    check = clean(ans.check_question) or (spare.check_question if spare else "") \
        or FALLBACK[lang]["check"]
    return TutorAnswer(diagnosis, hints, check)


class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, messages: list[dict], retry: bool = False, timeout: float = 25.0) -> str:
        last = messages[-1]["content"]
        lang = "kk" if "Язык: kk" in last else "ru"
        answers = dict(re.findall(r"(Верный ответ|Ответ ученика): (.*)", last))
        right = is_same_answer(answers.get("Ответ ученика", ""), answers.get("Верный ответ", "-"))
        ans = TutorAnswer(FALLBACK[lang]["right" if right else "wrong"],
                          FALLBACK[lang]["hints"][:2], FALLBACK[lang]["check"])
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))

    def generate(self, messages: list[dict], retry: bool = False, timeout: float = 25.0) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        sampling = {"do_sample": True, "temperature": 0.7} if retry else {"do_sample": False}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, **sampling)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.request_errors = (requests.RequestException, ValueError, KeyError, IndexError)
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        self.grammar = os.getenv("JSON_GRAMMAR", "1") == "1"

    def ready(self) -> bool:
        try:
            return self.session.get(self.url.rsplit("/v1/", 1)[0] + "/health", timeout=1).ok
        except self.request_errors:
            return False

    def generate(self, messages: list[dict], retry: bool = False, timeout: float = 25.0) -> str:
        body = {
            "messages": messages,
            "temperature": 0.7 if retry else 0,
            "seed": 7,
            "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.grammar:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        try:
            resp = self.session.post(self.url, timeout=timeout, json=body)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except self.request_errors:
            # упавший или зависший llama-server: страж достроит ответ до валидного формата
            return ""


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        csv_path = Path(os.getenv("RETRIEVAL_CSV", ROOT / "data" / "train.csv"))
        self.retriever = ErrorRetriever(csv_path) if os.getenv("RETRIEVAL", "1") == "1" else None
        self.retries = int(os.getenv("LEAK_RETRIES", "1"))
        self.prompt_mode = os.getenv("PROMPT_MODE", "fewshot")
        self.new_topic_plan = os.getenv("NEW_TOPIC_PLAN", "1") == "1"

    def backend_ready(self) -> bool:
        ready = getattr(self.backend, "ready", None)
        return ready() if ready else True

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (ответ после стража или None, сырой текст модели)."""
        row = {**row, "language": normalize_language(row.get("language"))}
        example, similarity = self.retriever.lookup(row) if self.retriever else (None, 1.0)
        if self.new_topic_plan and similarity < THRESHOLD:
            # темы нет в train.csv: без образца модель пишет бессвязные шаги (см. app/plans.py)
            plan = new_topic_plan(row)
            return sanitize(TutorAnswer(plan["diagnosis"], plan["hint_steps"], plan["check_question"]),
                            row, None), ""
        messages = build_messages(row, example, self.prompt_mode)
        started = time.monotonic()
        raw = self.backend.generate(messages, timeout=ANSWER_BUDGET_S)
        parsed = parse_answer(raw)
        for _ in range(self.retries):
            if parsed is not None and language_ok(parsed, row["language"]) \
                    and not leaking_parts(parsed, row):
                break
            left = ANSWER_BUDGET_S - (time.monotonic() - started)
            # ответ дольше 30 с жюри засчитывает пустым: очищенный первый ответ лучше опоздавшего второго
            if left < MIN_RETRY_S:
                break
            raw = self.backend.generate(messages, retry=True, timeout=left)
            parsed = parse_answer(raw) or parsed
        if parsed is None:
            parsed = TutorAnswer("", [], "")
        if not language_ok(parsed, row["language"]):
            # ответ не на языке записи — это 0; нейтральные фразы на нужном языке дадут хоть что-то
            parsed = reference_answer(example) if example is not None else TutorAnswer("", [], "")
        return sanitize(parsed, row, example), raw
