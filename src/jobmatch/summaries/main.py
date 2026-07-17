"""
Запуск kimi-k2p6 на датасете summaries-test-corrected.
Простой промпт без JSON — модель возвращает только имя класса.

Использование:
  python -m jobmatch.summaries.main
  RUN_NAME=kimi-simple-summaries python -m jobmatch.summaries.main
"""

import os
import re
import sys
from typing import Any

from dotenv import load_dotenv
from langfuse import Langfuse
from openai import OpenAI
from sklearn.metrics import accuracy_score, f1_score

from jobmatch import config

load_dotenv()

DATASET_NAME = "summaries-test-corrected"
MODEL = "kimi-k2p6"
RUN_NAME = os.getenv("SUMMARIES_RUN_NAME", "kimi-simple-summaries")
MAX_ITEMS = 150

SYSTEM_PROMPT = (
    "Ты - опытный HR специалист, тебе на вход подается суммаризированное резюме и вакансия. "
    "Твоя задача - поставить резюме один из 3х классов:\n"
    "Good Fit - кандидат подходит под вакансию, возможны небольшие недочеты\n"
    "Potential Fit - большинство компетенций и навыков совпадают, но есть значимые пробелы\n"
    "No Fit - кандидат вовсе не подходит под вакансию\n"
    "верни только имя класса"
)

INT_TO_LABEL = {0: "No Fit", 1: "Potential Fit", 2: "Good Fit"}
LABEL_TO_INT = {v: k for k, v in INT_TO_LABEL.items()}
LABELS = ["Good Fit", "Potential Fit", "No Fit"]

client = config.lazy(lambda: OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL, timeout=60))
def _parse_label(text: str) -> tuple[int, str]:
    cleaned = text.strip()
    for int_val, label in INT_TO_LABEL.items():
        if re.search(re.escape(label), cleaned, re.IGNORECASE):
            return int_val, cleaned
    return 0, cleaned  # fallback → No Fit


def _call_llm(resume: str, job: str) -> int:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"## Резюме\n{resume}\n\n## Вакансия\n{job}"},
    ]
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0,
        )
        raw = response.choices[0].message.content or ""
        label_int, _ = _parse_label(raw)
        return label_int
    except Exception as e:
        print(f"LLM Error: {e}", file=sys.stderr)
        return 0


def _get_expected(item: Any) -> str:
    eo = item.expected_output
    if isinstance(eo, dict):
        eo = eo.get("label", eo.get("corrected_label", 0))
    if isinstance(eo, str):
        return eo
    return INT_TO_LABEL.get(int(eo), "No Fit")


def _get_field(inp: dict, *keys: str) -> str:
    """Получить первое непустое значение из цепочки ключей."""
    for key in keys:
        value = inp.get(key, "")
        if value:
            return value
    return ""


def _get_resume_and_job(inp: dict) -> tuple[str, str]:
    resume = _get_field(inp, "resume_text_summarized", "resume", "resume_text")
    job = _get_field(inp, "job_description_summarized", "job", "job_description_text")
    return resume, job


if __name__ == "__main__":
    print(f"Model   : {MODEL}")
    print(f"Dataset : {DATASET_NAME}")
    print(f"Run     : {RUN_NAME}")
    print(f"Items   : {MAX_ITEMS}\n")

    lf = Langfuse()
    print(f"Загрузка датасета '{DATASET_NAME}'...")
    dataset = lf.get_dataset(DATASET_NAME, fetch_items_page_size=100)
    data = dataset.items[:MAX_ITEMS]
    total = len(data)
    print(f"Загружено {total} семплов.\n")

    y_true, y_pred = [], []

    for i, item in enumerate(data, 1):
        resume, job = _get_resume_and_job(item.input)
        label_int = _call_llm(resume, job)
        predicted = INT_TO_LABEL[label_int]
        expected = _get_expected(item)

        status = "✓" if predicted == expected else "✗"
        print(f"  [{i}/{total}] {item.id}  {status}  predicted={predicted!r}  expected={expected!r}")

        y_true.append(expected)
        y_pred.append(predicted)

    # Метрики
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    f1_per = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    big_errors = sum(1 for t, p in zip(y_true, y_pred) if abs(LABEL_TO_INT[t] - LABEL_TO_INT[p]) == 2)

    print(f"\n{'='*50}")
    print(f"Run: {RUN_NAME} | Model: {MODEL}")
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  F1 macro        : {f1_macro:.4f}")
    for label, score in zip(LABELS, f1_per):
        print(f"  F1 {label:<16}: {score:.4f}")
    print(f"  Большие ошибки  : {big_errors}  (No Fit <-> Good Fit)")
    print(f"{'='*50}")

    lf.flush()
