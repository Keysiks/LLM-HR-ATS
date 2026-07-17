"""
Прогон kimi-k2p6 на семплах из датасета summaries-test-corrected.

Простой системный промпт — ответ только имя класса (без CoT, без JSON).
Langfuse используется только для чтения датасета (LANGFUSE_HOST=cloud.langfuse.com).
Метрики выводятся в терминал.

Использование:
  python -m jobmatch.summaries.runner
  RUN_NAME=kimi-v2 MAX_ITEMS=50 python -m jobmatch.summaries.runner
"""

import json
import logging
import os
import time

from dotenv import load_dotenv

load_dotenv()

from langfuse import Langfuse
from openai import OpenAI
from sklearn.metrics import accuracy_score, f1_score

logging.basicConfig(level=logging.WARNING)
for logger_name in ["httpx", "langfuse"]:
    logging.getLogger(logger_name).setLevel(logging.WARNING)
logging.getLogger("opentelemetry").setLevel(logging.ERROR)

MODEL    = os.getenv("MODEL_NAME", "kimi-k2p6")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://hydragpt.ru/v1")
API_KEY  = os.getenv("OpenAI_Token")

DATASET_NAME = os.getenv("DATASET", "summaries-test-corrected")
RUN_NAME     = os.getenv("RUN_NAME", "kimi-summaries-simple-prompt")
MAX_ITEMS    = int(os.getenv("MAX_ITEMS", "100"))

SYSTEM_PROMPT = """\
Ты - опытный HR специалист, тебе на вход подается суммаризированное резюме и вакансия. \
Твоя задача - поставить резюме один из 3х классов:
Good Fit - кандидат подходит под вакансию, возможны небольшие недочеты. \
Не стоит откидывать кандидата, если у него старый, но при этом абсолютно подходящий стек
Potential Fit - большинство компетенций и навыков совпадают, но есть значимые пробелы
No Fit - кандидат вовсе не подходит под вакансию

верни только имя класса"""

# ── Маппинги ─────────────────────────────────────────────────────────────────
LABELS       = ["Good Fit", "Potential Fit", "No Fit"]
INT_TO_LABEL = {0: "No Fit", 1: "Potential Fit", 2: "Good Fit"}
LABEL_TO_INT = {v: k for k, v in INT_TO_LABEL.items()}


def format_input(inp: dict) -> str:
    resume = inp.get("resume_text_summarized", {})
    job    = inp.get("job_description_summarized", {})
    return (
        f"РЕЗЮМЕ:\n{json.dumps(resume, ensure_ascii=False, indent=2)}"
        f"\n\nВАКАНСИЯ:\n{json.dumps(job, ensure_ascii=False, indent=2)}"
    )


def expected_to_label(expected_output) -> str:
    if isinstance(expected_output, dict):
        return INT_TO_LABEL.get(expected_output.get("label", 0), "No Fit")
    if isinstance(expected_output, int):
        return INT_TO_LABEL.get(expected_output, "No Fit")
    return str(expected_output).strip()


def parse_response(raw: str) -> str:
    raw_lower = raw.lower()
    for label in LABELS:
        if label.lower() in raw_lower:
            return label
    return "No Fit"


def call_kimi(client: OpenAI, text: str) -> str:
    last_error = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": text},
                ],
                temperature=0,
            )
            if resp.choices:
                return resp.choices[0].message.content.strip()
            else:
                last_error = "Пустой ответ от API"
        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(2 ** attempt)
    return f"ERROR: {last_error}"


def count_errors_by_distance(y_true, y_pred, distance):
    """Подсчёт ошибок на заданном расстоянии в пространстве лейблов."""
    return sum(1 for t, p in zip(y_true, y_pred)
               if abs(LABEL_TO_INT.get(t, 0) - LABEL_TO_INT.get(p, 0)) == distance)


def main():
    lf = Langfuse()
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    print(f"Датасет : {DATASET_NAME}")
    print(f"Модель  : {MODEL}")
    print(f"Run     : {RUN_NAME}")
    print(f"Семплов : {MAX_ITEMS}\n")

    dataset = lf.get_dataset(DATASET_NAME, fetch_items_page_size=100)
    items   = dataset.items[:MAX_ITEMS]
    total   = len(items)

    y_true, y_pred = [], []

    for i, item in enumerate(items):
        text      = format_input(item.input)
        exp_label = expected_to_label(item.expected_output)

        raw        = call_kimi(client, text)
        pred_label = parse_response(raw)

        correct = pred_label == exp_label
        status  = "✓" if correct else "✗"
        print(
            f"  [{i+1:>3}/{total}] {item.id:<12} {status}  "
            f"pred={pred_label!r:<18} expected={exp_label!r:<18} raw={raw!r}"
        )

        y_true.append(exp_label)
        y_pred.append(pred_label)

    acc      = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    f1_per   = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)

    big_err = count_errors_by_distance(y_true, y_pred, 2)
    mid_err = count_errors_by_distance(y_true, y_pred, 1)

    print(f"\n{'='*55}")
    print(f"Run     : {RUN_NAME}")
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  F1 macro        : {f1_macro:.4f}")
    for label, score in zip(LABELS, f1_per):
        print(f"  F1 {label:<18}: {score:.4f}")
    print(f"  Большие ошибки  : {big_err}   (No Fit <-> Good Fit)")
    print(f"  Средние ошибки  : {mid_err}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
