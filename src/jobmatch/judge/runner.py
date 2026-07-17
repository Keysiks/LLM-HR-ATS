"""
LLM Judge на рубричном промпте — основной прогон (Kimi 2.6 через HydraGPT).

Читает пары из CSV, оценивает каждую и дозаписывает результат в JSONL.
Уже обработанные ID пропускаются, прогон можно прерывать и продолжать.

Запуск:
    python -m jobmatch.judge.runner
    python -m jobmatch.judge.runner --concurrency 20
    python -m jobmatch.judge.runner --output results/my.jsonl
"""

import argparse
import asyncio
import json
import logging
import os
import re
from pathlib import Path

import pandas as pd
from openai import OpenAI
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from jobmatch import config
from jobmatch.prompts.rubric import SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Конфиг
# ---------------------------------------------------------------------------
DATA_FILE   = config.DATA_DIR / "test_raw_corrected.csv"
DEFAULT_OUT = config.RESULTS_DIR / "judge_rubric_kimi.jsonl"

BASE_URL     = config.OPENAI_BASE_URL
MODEL_NAME   = config.MODEL_NAME
MAX_TOKENS   = 1024
MAX_RETRIES  = 3

LABEL_MAP    = config.LABEL_MAP
_SORTED_KEYS = sorted(LABEL_MAP.items(), key=lambda x: -len(x[0]))
LABEL_NAMES  = ["No Fit", "Potential Fit", "Good Fit"]  # sorted by label_int

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Парсинг ответа
# ---------------------------------------------------------------------------

def parse_label(text: str) -> int:
    """Parse label from model response: first match wins."""
    for label_str, label_int in _SORTED_KEYS:
        if re.search(rf"Класс:\s*{re.escape(label_str)}", text, re.IGNORECASE):
            return label_int
    for label_str, label_int in _SORTED_KEYS:
        if label_str.lower() in text.lower():
            return label_int
    logger.warning("Label parse failed: %s", text[:120])
    return -1

# ---------------------------------------------------------------------------
# Один API-вызов
# ---------------------------------------------------------------------------

async def call_model(
    client: OpenAI,
    semaphore: asyncio.Semaphore,
    resume: str,
    job: str,
) -> str:
    user_msg = f"=== РЕЗЮМЕ ===\n{resume.strip()}\n\n=== ВАКАНСИЯ ===\n{job.strip()}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]
    for attempt in range(MAX_RETRIES + 1):
        async with semaphore:
            try:
                resp = await asyncio.to_thread(
                    client.chat.completions.create,
                    model=MODEL_NAME,
                    temperature=0.0,
                    messages=messages,
                    max_tokens=MAX_TOKENS,
                )
                content = resp.choices[0].message.content
                if content:
                    return content
                logger.warning("Empty response, retrying (attempt %d)", attempt + 1)
            except Exception as exc:
                logger.error("API error (attempt %d): %s", attempt + 1, exc)
                if attempt == MAX_RETRIES:
                    return f"ERROR: {exc}"
        if attempt < MAX_RETRIES:
            await asyncio.sleep(2.0 * (2 ** attempt))
    return ""

# ---------------------------------------------------------------------------
# Обработка одного сэмпла
# ---------------------------------------------------------------------------

async def process_sample(
    client: OpenAI,
    semaphore: asyncio.Semaphore,
    sample: dict,
) -> dict:
    raw = await call_model(
        client, semaphore,
        sample["resume_text"],
        sample["job_description_text"],
    )
    return {
        "id":         sample["id"],
        "label_true": int(sample["label"]),
        "label_pred": parse_label(raw),
        "response":   raw,
    }

# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def print_metrics(results: list[dict]) -> None:
    valid = [r for r in results if r["label_pred"] != -1]
    if len(results) > len(valid):
        print(f"\n⚠️  Ошибок парсинга (label_pred=-1): {len(results) - len(valid)}")

    y_true = [r["label_true"] for r in valid]
    y_pred = [r["label_pred"] for r in valid]
    order  = [0, 1, 2]
    names  = ["No Fit", "Potential Fit", "Good Fit"]

    print(f"\nF1 macro={f1_score(y_true, y_pred, labels=order, average='macro', zero_division=0):.4f}")
    print()
    print(classification_report(y_true, y_pred, labels=order, target_names=names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=order)
    print("── Confusion matrix (rows=true, cols=pred) ──")
    print(f"{'':20s}" + "".join(f"{n:>15s}" for n in names) + "  ← predicted")
    for i, name in enumerate(names):
        row = "".join(f"{cm[i, j]:>15d}" for j in range(3))
        print(f"  {name:<18s}{row}")

    print("\n── Error flow (top misclassifications) ──")
    errors = []
    for i, tn in enumerate(names):
        total = cm[i].sum()
        for j, pn in enumerate(names):
            if i != j and cm[i, j] > 0:
                errors.append((cm[i, j], tn, pn, cm[i, j] / total * 100))
    for count, tn, pn, pct in sorted(errors, reverse=True)[:8]:
        print(f"  {tn:<16s} → {pn:<16s}: {count:>4d}  ({pct:.0f}%)")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main(output_path: Path, concurrency: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df      = pd.read_csv(DATA_FILE)
    samples = df[["id", "resume_text", "job_description_text", "label"]].to_dict("records")

    # Resume: пропускаем уже обработанные успешно
    done: dict[str, dict] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("label_pred", -1) != -1:
                    done[str(r["id"])] = r
            except Exception:
                pass

    pending = [s for s in samples if str(s["id"]) not in done]

    print(f"Модель       : {MODEL_NAME}  ({BASE_URL})")
    print(f"Датасет      : {DATA_FILE.name}  ({len(samples)} строк)")
    print(f"Готово       : {len(done)},  осталось: {len(pending)}")
    print(f"Concurrency  : {concurrency}")
    print(f"Вывод        : {output_path}")

    if pending:
        client    = OpenAI(api_key=config.require("OpenAI_Token"), base_url=BASE_URL)
        semaphore = asyncio.Semaphore(concurrency)
        file_lock = asyncio.Lock()
        pbar      = tqdm(total=len(pending), desc="kimi judge")

        async def process_and_save(s: dict) -> dict:
            result = await process_sample(client, semaphore, s)
            async with file_lock:
                with open(output_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                pbar.update(1)
            return result

        new_results = await asyncio.gather(
            *(process_and_save(s) for s in pending),
            return_exceptions=True,
        )
        pbar.close()

        for r in new_results:
            if isinstance(r, Exception):
                logger.error("Sample failed: %s", r)
            else:
                done[str(r["id"])] = r

    print_metrics(list(done.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",      type=Path, default=DEFAULT_OUT)
    parser.add_argument("--concurrency", type=int,  default=int(os.getenv("MAX_CONCURRENT", "20")))
    args = parser.parse_args()
    asyncio.run(main(args.output, args.concurrency))
