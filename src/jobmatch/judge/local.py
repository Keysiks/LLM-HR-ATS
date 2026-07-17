"""
Запуск prompt_reg на локальном CSV через kimi-k2p6 (HydraGPT).
Никакого Langfuse — данные из CSV, результаты в logs/.

Использование:
  python -m jobmatch.judge.local
  CSV=data/test_raw_corrected.csv RUN_NAME=reg-local python -m jobmatch.judge.local
  MAX_ITEMS=50 python -m jobmatch.judge.local   # быстрый тест
"""

import csv
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import jobmatch.prompts.rubric
from jobmatch import config
from jobmatch.prompts.rubric import SYSTEM_PROMPT

load_dotenv()

# ─── Константы ────────────────────────────────────────────────────────────────
CSV_PATH  = Path(os.getenv("CSV",      "data/test_raw_corrected.csv"))
RUN_NAME  = os.getenv("RUN_NAME",     "reg-prompt-kimi")
MODEL     = os.getenv("MODEL_NAME",   "kimi-k2p6")
MAX_ITEMS = int(os.getenv("MAX_ITEMS", "0")) or None

PROMPT_PATH = Path(jobmatch.prompts.rubric.__file__)
LOGS_DIR    = Path(__file__).parent / "logs"

LABELS       = ["No Fit", "Potential Fit", "Good Fit"]
INT_TO_LABEL = dict(enumerate(LABELS))
LABEL_TO_INT = {v: k for k, v in INT_TO_LABEL.items()}

# ─── Промпт ───────────────────────────────────────────────────────────────────


# ─── LLM ──────────────────────────────────────────────────────────────────────
_CLIENT = config.lazy(lambda: OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL, timeout=60.0))
_CLASS_RE = re.compile(r"Класс\s*:\s*(Good Fit|Potential Fit|No Fit)", re.IGNORECASE)

def _call(resume: str, job: str) -> tuple[str, str]:
    """Возвращает (label_str, full_response)."""
    user_msg = f"## Описание вакансии\n{job}\n\n## Резюме кандидата\n{resume}"
    try:
        resp = _CLIENT.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0,
        )
        text = resp.choices[0].message.content or ""
    except Exception as exc:
        return "No Fit", f"ERROR: {exc}"

    m = _CLASS_RE.search(text)
    if m:
        return m.group(1), text.strip()

    lower = text.lower()
    for label in LABELS:
        if label.lower() in lower:
            return label, text.strip()

    return "No Fit", f"PARSE_ERROR: {text[:300]}"

# ─── Метрики ──────────────────────────────────────────────────────────────────
def _print_metrics(y_true: list, y_pred: list, run_name: str) -> None:
    f1_macro = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)

    print(f"\n{'='*60}")
    print(f"Run: {run_name}")
    print(f"F1 macro={f1_macro:.4f}\n")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print("── Confusion matrix (rows=true, cols=pred) ──")
    print(f"{'':18s}  {'NF':>6}  {'PF':>6}  {'GF':>6}  ← predicted")
    for label, row in zip(LABELS, cm):
        print(f"  {label:<16}  {row[0]:>6}  {row[1]:>6}  {row[2]:>6}")

    error_counts = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    true_counts = Counter(y_true)
    print("\n── Error flow (true → pred, top misclassifications) ──")
    for (t, p), cnt in error_counts.most_common(8):
        pct = cnt / true_counts[t] * 100
        print(f"  {t:<16} → {p:<16}: {cnt:>4}  ({pct:.0f}% of true {t})")

    diffs      = [abs(LABEL_TO_INT[t] - LABEL_TO_INT[p]) for t, p in zip(y_true, y_pred)]
    big_errors = sum(1 for d in diffs if d == 2)
    mid_errors = sum(1 for d in diffs if d == 1)
    print(f"\n── Большие ошибки (NF↔GF): {big_errors}")
    print(f"── Средние ошибки (±1 класс): {mid_errors}")
    print(f"{'='*60}\n")

# ─── Главная функция ──────────────────────────────────────────────────────────
def run() -> None:
    full_run_name = f"{RUN_NAME}__{MODEL}"
    print(f"Model    : {MODEL}")
    print(f"CSV      : {CSV_PATH}")
    print(f"Run      : {full_run_name}")
    print(f"Prompt   : {PROMPT_PATH.name}\n")

    df = pd.read_csv(CSV_PATH)
    if MAX_ITEMS:
        df = df.head(MAX_ITEMS)
    total = len(df)

    y_true = []
    y_pred = []
    log_rows = []

    for i, row in enumerate(df.itertuples(), start=1):
        print(f"  [{i:>4}/{total}] {row.id}  → запрос...", end="\r", flush=True)
        predicted, response = _call(row.resume_text, row.job_description_text)
        expected = INT_TO_LABEL[int(row.label)]
        correct  = predicted == expected

        status = "✓" if correct else "✗"
        print(f"  [{i:>4}/{total}] {row.id}  {status}  pred={predicted!r:<16} exp={expected!r}")

        y_true.append(expected)
        y_pred.append(predicted)
        log_rows.append({
            "id":        row.id,
            "predicted": predicted,
            "expected":  expected,
            "correct":   correct,
            "response":  response[:600],
        })

    _print_metrics(y_true, y_pred, full_run_name)

    LOGS_DIR.mkdir(exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"{full_run_name}__{ts}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "predicted", "expected", "correct", "response"])
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Лог сохранён: {log_path}")


if __name__ == "__main__":
    run()
