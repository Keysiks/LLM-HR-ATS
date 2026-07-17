"""
Запуск prompt_reg на датасете Langfuse через kimi-k2p6 (HydraGPT).

Промпт берётся из baselines/llm_judge/prompt_reg.txt.
Ответ — структурированный текст, парсится по строке «Класс: ...».

Использование:
  python -m jobmatch.judge.langfuse_runner
  DATASET=summaries-test-corrected RUN_NAME=reg-v2 python -m jobmatch.judge.langfuse_runner
  MAX_ITEMS=50 python -m jobmatch.judge.langfuse_runner          # быстрый тест на 50 примерах
"""

import csv
import logging
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langfuse import Evaluation, Langfuse
from langfuse.experiment import ExperimentItemResult
from openai import OpenAI
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

import jobmatch.prompts.rubric
from jobmatch import config
from jobmatch.prompts.rubric import SYSTEM_PROMPT

load_dotenv()

logging.basicConfig(level=logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("langfuse").setLevel(logging.WARNING)

# ─── Константы ────────────────────────────────────────────────────────────────
DATASET_NAME   = os.getenv("DATASET",       "summaries-test-corrected")
RUN_NAME       = os.getenv("RUN_NAME",      "reg-prompt-kimi")
MODEL          = os.getenv("MODEL_NAME",    "kimi-k2p6")
API_KEY        = config.OPENAI_API_KEY
BASE_URL       = config.OPENAI_BASE_URL

# Порядок соответствует примеру из задания
LABELS       = ["No Fit", "Potential Fit", "Good Fit"]
INT_TO_LABEL = {i: label for i, label in enumerate(LABELS)}
LABEL_TO_INT = {label: i for i, label in enumerate(LABELS)}

PROMPT_PATH = Path(jobmatch.prompts.rubric.__file__)
LOGS_DIR    = Path(__file__).parent / "logs"

MAX_ERROR_TEXT_LEN     = 400
MAX_RESPONSE_TEXT_LEN  = 600
TOP_MISCLASSIFICATIONS = 8

LANGFUSE_RETRIES      = 3
LANGFUSE_RETRY_DELAY  = 2.0
SKIP_LANGFUSE         = os.getenv("SKIP_LANGFUSE", "false").lower() == "true"


# ─── Загрузка промпта ─────────────────────────────────────────────────────────


_OPENAI_CLIENT = config.lazy(lambda: OpenAI(api_key=API_KEY, base_url=BASE_URL))
# ─── Парсинг ответа LLM ───────────────────────────────────────────────────────
_CLASS_RE = re.compile(
    r"Класс\s*:\s*(Good Fit|Potential Fit|No Fit)", re.IGNORECASE
)

_FALLBACK_KEYWORDS = [
    ("Good Fit", "good fit"),
    ("Potential Fit", "potential fit"),
    ("No Fit", "no fit"),
]


def _normalize_label(value) -> str:
    """
    Преобразует ожидаемый результат датасета в строку с названием класса.
    Примеры: {'label': 0} → 'No Fit', 1 → 'Potential Fit', 'Good Fit' → 'Good Fit'
    """
    if isinstance(value, dict):
        value = value.get("label", 0)
    if isinstance(value, int):
        return INT_TO_LABEL.get(value, "No Fit")
    return str(value)


def _parse_response(text: str) -> tuple[int, str]:
    """
    Извлекает класс из текстового ответа судьи.
    Возвращает (label_int, full_text).
    """
    m = _CLASS_RE.search(text)
    if m:
        return LABEL_TO_INT[m.group(1)], text.strip()

    # Fallback поиск по ключевым словам
    lower = text.lower()
    for label, keyword in _FALLBACK_KEYWORDS:
        if keyword in lower:
            return LABEL_TO_INT[label], text.strip()

    return 0, f"PARSE_ERROR: {text[:MAX_ERROR_TEXT_LEN]}"


# ─── Вызов LLM ────────────────────────────────────────────────────────────────
def _call_llm(resume: str, job: str) -> tuple[int, str]:
    """
    Вызывает kimi-k2p6 через HydraGPT с prompt_reg в качестве system-промпта.
    Возвращает (label_int, full_response_text).
    """
    user_message = (
        f"## Описание вакансии\n{job}\n\n"
        f"## Резюме кандидата\n{resume}"
    )
    try:
        response = _OPENAI_CLIENT.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            temperature=0,
        )
        text = response.choices[0].message.content or ""
        return _parse_response(text)
    except Exception as exc:
        return 0, f"ERROR: {exc}"


# ─── Метрики ──────────────────────────────────────────────────────────────────
def _print_confusion_matrix(y_true: list, y_pred: list) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print("\n── Confusion matrix (rows=true, cols=pred) ──")
    print(f"{'':18s}  {'NF':>6}  {'PF':>6}  {'GF':>6}  ← predicted")
    for label, row in zip(LABELS, cm):
        print(f"  {label:<16}  {row[0]:>6}  {row[1]:>6}  {row[2]:>6}")


def _print_error_flow(y_true: list, y_pred: list) -> None:
    errors      = Counter()
    counts_true = Counter(y_true)
    for t, p in zip(y_true, y_pred):
        if t != p:
            errors[(t, p)] += 1

    print("\n── Error flow (true → pred, top misclassifications) ──")
    for (t, p), cnt in errors.most_common(TOP_MISCLASSIFICATIONS):
        pct = cnt / counts_true[t] * 100
        print(f"  {t:<16} → {p:<16}: {cnt:>4}  ({pct:.0f}% of true {t})")


def _compute_metrics(
    y_true: list, y_pred: list, run_name: str
) -> list[Evaluation]:
    acc      = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    f1_per   = f1_score(y_true, y_pred, labels=LABELS, average=None,   zero_division=0)

    error_diffs = [
        abs(LABEL_TO_INT[t] - LABEL_TO_INT[p])
        for t, p in zip(y_true, y_pred)
    ]
    big_errors    = sum(1 for d in error_diffs if d == 2)
    medium_errors = sum(1 for d in error_diffs if d == 1)

    print(f"\n{'='*60}")
    print(f"Run: {run_name}")
    print(f"F1 macro={f1_macro:.4f}\n")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))
    _print_confusion_matrix(y_true, y_pred)
    _print_error_flow(y_true, y_pred)
    print(f"\n── Большие ошибки (NF↔GF): {big_errors}")
    print(f"── Средние ошибки (±1 класс): {medium_errors}")
    print(f"{'='*60}\n")

    return [
        Evaluation(name="accuracy",         value=round(acc,              4)),
        Evaluation(name="f1_macro",          value=round(f1_macro,         4)),
        Evaluation(name="f1_no_fit",         value=round(float(f1_per[0]), 4)),
        Evaluation(name="f1_potential_fit",  value=round(float(f1_per[1]), 4)),
        Evaluation(name="f1_good_fit",       value=round(float(f1_per[2]), 4)),
        Evaluation(
            name="big_errors", value=big_errors,
            comment="No Fit <-> Good Fit (разница в 2 класса)",
        ),
        Evaluation(
            name="medium_errors", value=medium_errors,
            comment="Разница в 1 класс",
        ),
    ]


# ─── Загрузка датасета из Langfuse (с retry) ──────────────────────────────────
def _load_dataset(dataset_name: str):
    lf = Langfuse()
    for attempt in range(1, LANGFUSE_RETRIES + 1):
        try:
            return lf.get_dataset(dataset_name, fetch_items_page_size=100)
        except Exception as exc:
            print(f"  Попытка {attempt}/{LANGFUSE_RETRIES} не удалась: {exc}")
            if attempt < LANGFUSE_RETRIES:
                time.sleep(LANGFUSE_RETRY_DELAY)
    raise RuntimeError(
        f"Не удалось загрузить датасет '{dataset_name}' после {LANGFUSE_RETRIES} попыток"
    )


# ─── Сохранение лога ──────────────────────────────────────────────────────────
def _save_log(log_rows: list[dict], full_run_name: str) -> None:
    LOGS_DIR.mkdir(exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"{full_run_name}__{ts}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "predicted", "expected", "correct", "response"]
        )
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Лог сохранён: {log_path}")


# ─── Вспомогательная функция для обработки одного примера ────────────────────
def _process_item(item, counter: int, total: int) -> tuple[str, str, bool, str]:
    """
    Обрабатывает один пример: извлекает данные, вызывает LLM, возвращает результаты.
    Возвращает (predicted, expected, correct, full_text).
    """
    inp    = item.input
    resume = inp.get("resume") or inp.get("resume_text", "")
    job    = inp.get("job")    or inp.get("job_description_text", "")

    label_int, full_text = _call_llm(resume, job)
    predicted = INT_TO_LABEL[label_int]
    expected  = _normalize_label(item.expected_output)
    correct   = predicted == expected

    status = "✓" if correct else "✗"
    print(f"  [{counter:>4}/{total}] {item.id}  {status}  pred={predicted!r:<16} exp={expected!r}")

    return predicted, expected, correct, full_text


# ─── Режим без Langfuse: простой цикл ─────────────────────────────────────────
def _run_local(data, total: int, full_run_name: str) -> list[dict]:
    """Прогон без lf.run_experiment() — только LLM + локальный CSV."""
    log_rows: list[dict] = []

    for counter, item in enumerate(data, start=1):
        predicted, expected, correct, full_text = _process_item(item, counter, total)
        log_rows.append({
            "id":        item.id,
            "predicted": predicted,
            "expected":  expected,
            "correct":   correct,
            "response":  full_text[:MAX_RESPONSE_TEXT_LEN],
        })

    return log_rows


# ─── Режим с Langfuse: lf.run_experiment() ────────────────────────────────────
def _run_with_langfuse(lf: Langfuse, data, total: int, full_run_name: str) -> list[dict]:
    """Прогон через lf.run_experiment() — трейсинг + эксперимент в Langfuse."""
    log_rows: list[dict] = []
    counter = 0

    def task(*, item, **kwargs) -> str:
        nonlocal counter
        counter += 1
        predicted, expected, correct, full_text = _process_item(item, counter, total)

        lf.update_current_span(
            name=full_run_name,
            metadata={"predicted": predicted, "expected": expected, "correct": correct},
        )

        log_rows.append({
            "id": item.id, "predicted": predicted, "expected": expected,
            "correct": correct, "response": full_text[:MAX_RESPONSE_TEXT_LEN],
        })
        return predicted

    def correctness_evaluator(*, output, expected_output, **kwargs):
        exp_str = _normalize_label(expected_output)
        return [
            Evaluation(
                name="correct",
                value=1.0 if output == exp_str else 0.0,
                comment=f"predicted={output!r}, expected={exp_str!r}",
            ),
            Evaluation(name="predicted_label", value=output, data_type="CATEGORICAL"),
        ]

    def run_metrics(*, item_results: List[ExperimentItemResult], **kwargs):
        y_true = [_normalize_label(r.item.expected_output) for r in item_results]
        y_pred = [r.output if r.output in LABELS else "No Fit" for r in item_results]
        return _compute_metrics(y_true, y_pred, full_run_name)

    lf.run_experiment(
        name="resume-job-fit",
        run_name=full_run_name,
        data=data,
        task=task,
        evaluators=[correctness_evaluator],
        run_evaluators=[run_metrics],
    )
    return log_rows


# ─── Точка входа ──────────────────────────────────────────────────────────────
def run(
    dataset_name: str     = DATASET_NAME,
    run_name: str         = RUN_NAME,
    max_items: int | None = None,
    skip_langfuse: bool   = SKIP_LANGFUSE,
) -> None:
    lf            = Langfuse()
    full_run_name = f"{run_name}__{MODEL}"

    mode = "локальный (без Langfuse-трейсинга)" if skip_langfuse else "Langfuse experiment"
    print(f"Provider : hydragpt | Model : {MODEL}")
    print(f"Dataset  : {dataset_name}")
    print(f"Run      : {full_run_name}")
    print(f"Prompt   : {PROMPT_PATH.name}")
    print(f"Режим    : {mode}")

    print(f"\nЗагрузка датасета '{dataset_name}' из Langfuse...")
    dataset = _load_dataset(dataset_name)
    data    = dataset.items[:max_items] if max_items else dataset.items
    total   = len(data)
    print(f"Загружено {total} примеров.\n")

    if skip_langfuse:
        log_rows = _run_local(data, total, full_run_name)
        # Считаем метрики локально
        y_true = [r["expected"]  for r in log_rows]
        y_pred = [r["predicted"] for r in log_rows]
        _compute_metrics(y_true, y_pred, full_run_name)
    else:
        log_rows = _run_with_langfuse(lf, data, total, full_run_name)

    _save_log(log_rows, full_run_name)


if __name__ == "__main__":
    run(
        dataset_name = os.getenv("DATASET",       DATASET_NAME),
        run_name     = os.getenv("RUN_NAME",      RUN_NAME),
        max_items    = int(os.getenv("MAX_ITEMS", "0")) or None,
        skip_langfuse = SKIP_LANGFUSE,
    )
