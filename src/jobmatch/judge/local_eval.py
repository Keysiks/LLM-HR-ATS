"""
Локальный прогон LLM Judge на data/test_raw_corrected.csv.

Использует промпт из baselines/llm_judge/prompt_reg.txt,
провайдер: Yandex Cloud, модель qwen3.6-35b-a3b/latest.
Метрики считаются локально, Langfuse не используется.

Использование:
    python -m jobmatch.judge.local_eval
    python -m jobmatch.judge.local_eval --concurrency 20
    python -m jobmatch.judge.local_eval --output results/my_run.jsonl
"""

import argparse
import asyncio
import json
import logging
import os
import re
from pathlib import Path

import pandas as pd

from jobmatch import config
from dotenv import load_dotenv
from openai import AsyncOpenAI
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

load_dotenv()

# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "test_raw_corrected.csv"
PROMPT_FILE = ROOT / "baselines" / "llm_judge" / "prompt_reg.txt"
DEFAULT_OUTPUT = (
    ROOT / "baselines" / "llm_judge" / "results" / "test_raw_corrected_yandex_qwen.jsonl"
)

# ---------------------------------------------------------------------------
# Конфиг — Yandex Cloud
# ---------------------------------------------------------------------------
YANDEX_KEY     = config.YANDEX_KEY
YANDEX_FOLDER = os.getenv("YANDEX_CLOUD_FOLDER", "")
YANDEX_MODEL = os.getenv("YANDEX_CLOUD_MODEL", "qwen3.6-35b-a3b/latest")
YANDEX_BASE_URL = "https://ai.api.cloud.yandex.net/v1"

FULL_MODEL = f"gpt://{YANDEX_FOLDER}/{YANDEX_MODEL}"
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "20"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "5000"))

LABEL_MAP = {"Good Fit": 2, "Potential Fit": 1, "No Fit": 0}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}
LABEL_NOT_FOUND = -1  # код ошибки парсинга метки

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Загрузка промпта
# ---------------------------------------------------------------------------

# Финальная инструкция по формату — перебивает секцию "ФОРМАТ ОТВЕТА" из prompt_reg.txt
_FORMAT_OVERRIDE = """

═══ ФОРМАТ ОТВЕТА (СТРОГО) ═══
Выведи ТОЛЬКО ОДНУ строку — название класса без лишних слов, пояснений, знаков препинания:
Good Fit
или
Potential Fit
или
No Fit
Никакого другого текста."""


def load_system_prompt() -> str:
    """Читает system prompt из prompt_reg.txt и добавляет упрощённый формат ответа."""
    text = PROMPT_FILE.read_text(encoding="utf-8")
    try:
        ns: dict = {}
        exec(text, ns)  # noqa: S102
        return ns["SYSTEM_PROMPT"] + _FORMAT_OVERRIDE
    except Exception:
        match = re.search(r'SYSTEM_PROMPT\s*=\s*"""(.*?)"""', text, re.DOTALL)
        base = match.group(1).strip() if match else text.strip()
        return base + _FORMAT_OVERRIDE


def build_user_message(resume: str, job: str) -> str:
    return (
        f"=== РЕЗЮМЕ ===\n{resume.strip()}\n\n"
        f"=== ВАКАНСИЯ ===\n{job.strip()}"
    )


# ---------------------------------------------------------------------------
# Парсинг ответа
# ---------------------------------------------------------------------------

def parse_label(content: str) -> int:
    """Извлекает класс из текста ответа. Ищет строку 'Класс: ...' или метку в тексте."""
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("Класс:"):
            value = stripped.split(":", 1)[1].strip()
            label = _find_label_in_text(value)
            if label != -1:
                return label

    label = _find_label_in_text(content)
    if label != -1:
        return label

    logger.warning("Не удалось распарсить класс:\n%s", content[:300])
    return LABEL_NOT_FOUND


def _find_label_in_text(text: str) -> int:
    """Ищет метку класса в тексте (приоритет по длине названия)."""
    for label_str, label_int in sorted(LABEL_MAP.items(), key=lambda x: -len(x[0])):
        if label_str.lower() in text.lower():
            return label_int
    return LABEL_NOT_FOUND


def is_valid_result(result: dict) -> bool:
    """Проверяет, успешно ли был распарсен результат."""
    return result.get("label_pred", LABEL_NOT_FOUND) != LABEL_NOT_FOUND


# ---------------------------------------------------------------------------
# Асинхронный вызов Yandex Cloud Responses API
# ---------------------------------------------------------------------------

async def predict_one(
    client: AsyncOpenAI,
    sample: dict,
    system_prompt: str,
    semaphore: asyncio.Semaphore,
) -> dict:
    async with semaphore:
        user_msg = build_user_message(sample["resume_text"], sample["job_description_text"])
        try:
            response = await client.responses.create(
                model=FULL_MODEL,
                temperature=0.0,
                instructions=system_prompt,
                input=user_msg,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
            if response.status == "incomplete":
                reason = getattr(response.incomplete_details, "reason", "unknown")
                logger.warning("Incomplete response on %s: %s", sample["id"], reason)
            response_content = response.output_text or ""
            label = parse_label(response_content)
        except Exception as exc:
            logger.error("Ошибка на %s: %s", sample["id"], exc)
            response_content = f"ERROR: {exc}"
            label = -1

        return {
            "id": sample["id"],
            "label_pred": label,
            "label_true": int(sample["label"]),
            "response": response_content,
        }


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def print_metrics(y_true: list[int], y_pred: list[int]) -> None:
    labels_order = sorted(LABEL_MAP.values())
    label_names = [LABEL_NAMES[i] for i in labels_order]
    num_labels = len(labels_order)

    f1_macro = f1_score(y_true, y_pred, labels=labels_order, average="macro", zero_division=0)
    print(f"\nF1 macro={f1_macro:.4f}")
    print()
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels_order,
            target_names=label_names,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    print("── Confusion matrix (rows=true, cols=pred) ──")
    header = f"{'':18s}" + "".join(f"{n:>16s}" for n in label_names) + "  ← predicted"
    print(header)
    for i, row_name in enumerate(label_names):
        row = "".join(f"{cm[i, j]:>16d}" for j in range(num_labels))
        print(f"  {row_name:<16s}{row}")

    print("\n── Error flow (true → pred, top misclassifications) ──")
    errors = []
    for i, true_name in enumerate(label_names):
        total_true = cm[i].sum()
        for j, pred_name in enumerate(label_names):
            if i != j and cm[i, j] > 0:
                pct = (cm[i, j] / total_true * 100) if total_true > 0 else 0
                errors.append((cm[i, j], true_name, pred_name, pct))
    for count, true_name, pred_name, pct in sorted(errors, reverse=True)[:10]:
        print(f"  {true_name:<16s} → {pred_name:<16s}: {count:>4d}  ({pct:.0f}% of true {true_name})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_existing_results(output_path: Path) -> dict[str, dict]:
    """Загружает уже обработанные результаты из JSONL файла."""
    done: dict[str, dict] = {}
    if not output_path.exists():
        return done

    with open(output_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    if is_valid_result(r):
                        done[str(r["id"])] = r
                except Exception:
                    pass
    return done


async def main(output_path: Path, concurrency: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_FILE)
    samples = df[["id", "resume_text", "job_description_text", "label"]].to_dict("records")

    # Resume-friendly: пропускаем уже успешно обработанные
    done = load_existing_results(output_path)

    pending = [s for s in samples if str(s["id"]) not in done]
    print(f"Модель  : {FULL_MODEL}")
    print(f"Датасет : {DATA_FILE.name}  ({len(samples)} строк)")
    print(f"Готово  : {len(done)}, осталось: {len(pending)}, concurrency: {concurrency}")

    if pending:
        system_prompt = load_system_prompt()
        client = AsyncOpenAI(
            api_key=YANDEX_KEY,
            base_url=YANDEX_BASE_URL,
            project=YANDEX_FOLDER,
        )
        semaphore = asyncio.Semaphore(concurrency)
        file_lock = asyncio.Lock()

        pbar = tqdm(total=len(pending), desc="LLM Judge (Yandex Qwen)")

        async def process_and_save(sample: dict) -> dict:
            result = await predict_one(client, sample, system_prompt, semaphore)
            async with file_lock:
                with open(output_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                pbar.update(1)
            return result

        new_results = await asyncio.gather(
            *(process_and_save(s) for s in pending), return_exceptions=True
        )
        pbar.close()

        for r in new_results:
            if isinstance(r, Exception):
                logger.error("Task failed: %s", r)
                continue
            done[str(r["id"])] = r

    all_results = list(done.values())
    valid = [r for r in all_results if is_valid_result(r)]

    if len(all_results) > len(valid):
        print(f"\n⚠️  Ошибок (label_pred={LABEL_NOT_FOUND}): {len(all_results) - len(valid)}")

    y_true = [r["label_true"] for r in valid]
    y_pred = [r["label_pred"] for r in valid]

    print(f"\nРезультаты сохранены: {output_path}")
    print_metrics(y_true, y_pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Локальный прогон LLM Judge (Yandex Cloud)")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Путь к выходному JSONL файлу (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=MAX_CONCURRENT,
        help=f"Макс. параллельных запросов (default: {MAX_CONCURRENT})",
    )
    args = parser.parse_args()

    asyncio.run(main(output_path=args.output, concurrency=args.concurrency))
