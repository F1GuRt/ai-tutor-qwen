"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from app.tutor import Tutor, normalize_language

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str = ""
    language: str = "ru"
    task: str
    correct_answer: str
    student_answer: str

    # ответ ученика в закрытом наборе может прийти числом (JSON 4), а не строкой
    @field_validator("subject", "task", "correct_answer", "student_answer", mode="before")
    @classmethod
    def scalar_to_text(cls, value):
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            raise ValueError("ожидается строка или число")
        return str(value)

    @field_validator("language", mode="before")
    @classmethod
    def language_code(cls, value):
        return normalize_language(value)


@app.get("/health")
def health():
    if not tutor.backend_ready():
        return JSONResponse({"status": "backend_down"}, status_code=503)
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()
