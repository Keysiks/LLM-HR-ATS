"""
Оценка финального промпта из autoprompt_pipeline на val-501.

Запуск:
  python -m jobmatch.autoprompt.evaluate
  RUN_NAME=autoprompt-eval-gemini python -m jobmatch.autoprompt.evaluate
"""

import asyncio
import json
import os
import re
from pathlib import Path

import openai
from dotenv import load_dotenv
from langfuse import Langfuse
from sklearn.metrics import classification_report, f1_score
from tqdm.asyncio import tqdm

from jobmatch import config
from jobmatch.schemas import JudgeResponse
from jobmatch.evaluation.dataset import LANGFUSE_TRAIN_DATASET

load_dotenv()

PROMPT_FILE = Path(os.getenv("PROMPT_FILE", "autoprompt_results/final_prompt.txt"))
RUN_NAME = os.getenv("RUN_NAME", "autoprompt-eval-gemini")
PROVIDER = os.getenv("PROVIDER", "openrouter")
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "25"))

_PROVIDER_CONFIG = {
    "hydragpt": {
        "api_key": config.OPENAI_API_KEY,
        "base_url": config.OPENAI_BASE_URL,
        "default_model": config.MODEL_NAME or "kimi-k2p6",
    },
    "openrouter": {
        "api_key": os.getenv("OPENROUTER_KEY"),
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "google/gemini-2.0-flash-lite-001",
    },
}

_cfg = _PROVIDER_CONFIG.get(PROVIDER, _PROVIDER_CONFIG["openrouter"])
MODEL = os.getenv("MODEL_NAME", _cfg["default_model"])

LABEL_TO_INT = {"Good Fit": 2, "Potential Fit": 1, "No Fit": 0}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}

langfuse = Langfuse(
    public_key=config.LANGFUSE_PUBLIC_KEY,
    secret_key=config.LANGFUSE_SECRET_KEY,
    host=config.LANGFUSE_HOST,
)

client = config.lazy(lambda: openai.AsyncOpenAI(api_key=_cfg["api_key"],
    base_url=_cfg["base_url"],
    timeout=120,))
# ─── Парсинг ответа (robust, как в autoprompt_pipeline) ──────────────────────

_LABEL_NORMALIZE = {"good fit": "Good Fit", "potential fit": "Potential Fit", "no fit": "No Fit"}
_LABEL_FIELD_ALIASES = ("label", "class", "fit", "classification", "result", "category", "decision", "verdict", "match")
_SUMMARY_FIELD_ALIASES = ("summary", "reason", "reasoning", "explanation", "justification", "comment")


def _extract_field(data: dict, aliases: tuple, default: str = "") -> str:
    for key in aliases:
        if key in data:
            return str(data[key])
    return default


def _parse_response(content: str) -> tuple[int, str]:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", content)
    data = json.loads(cleaned)
    if isinstance(data, list):
        data = data[0]
    if "example" in data and isinstance(data["example"], dict):
        data = data["example"]

    # Попытка найти label по известным полям или форматам
    if "name" in data and "value" in data and str(data["name"]).lower() in ("label", "class", "fit"):
        label_val = str(data["value"])
    else:
        label_val = _extract_field(data, _LABEL_FIELD_ALIASES)

    if not label_val:
        for v in data.values():
            if isinstance(v, str) and v.lower().strip() in _LABEL_NORMALIZE:
                label_val = v
                break

    if not label_val:
        raise ValueError(f"label not found in: {list(data.keys())}")

    label_norm = _LABEL_NORMALIZE.get(label_val.lower().strip(), label_val)
    summary = _extract_field(data, _SUMMARY_FIELD_ALIASES, default="")

    parsed = JudgeResponse.model_validate({"label": label_norm, "summary": summary})
    return LABEL_TO_INT[parsed.label], parsed.summary


async def run_one(
    semaphore: asyncio.Semaphore,
    item,
    system_prompt: str,
    counter: list,
) -> dict:
    async with semaphore:
        inp = item.input
        resume = inp.get("resume") or inp.get("resume_text", "")
        job = inp.get("job") or inp.get("job_description_text", "")
        expected = item.expected_output

        user_msg = (
            f"## Описание вакансии\n{job}\n\n"
            f"## Резюме кандидата\n{resume}\n\n"
            "Верни JSON с двумя полями: "
            "\"label\" (одно из: \"Good Fit\", \"Potential Fit\", \"No Fit\") "
            "и \"summary\" (1-2 предложения обоснования на русском). "
            "Только реальные значения, не описание схемы."
        )

        try:
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            pred_int, _ = _parse_response(resp.choices[0].message.content)
            pred_str = INT_TO_LABEL[pred_int]
            correct = pred_str == expected
            return {"id": item.id, "pred": pred_int, "pred_str": pred_str,
                    "expected": expected, "correct": correct}

        except Exception as exc:
            return {"id": item.id, "pred": -1, "error": str(exc), "expected": expected}

        finally:
            counter[0] += 1


# ─── Точка входа ─────────────────────────────────────────────────────────────

async def main() -> None:
    if not PROMPT_FILE.exists():
        raise FileNotFoundError(f"Промпт не найден: {PROMPT_FILE}")

    system_prompt = PROMPT_FILE.read_text(encoding="utf-8").strip()

    print(f"Provider : {PROVIDER} | Model: {MODEL}")
    print(f"Run      : {RUN_NAME}")
    print(f"Prompt   : {PROMPT_FILE} ({len(system_prompt)} chars)")
    print(f"Dataset  : {LANGFUSE_TRAIN_DATASET}")
    print(f"Threads  : {MAX_CONCURRENT}\n")

    dataset = langfuse.get_dataset(LANGFUSE_TRAIN_DATASET, fetch_items_page_size=100)
    items = dataset.items
    print(f"Загружено {len(items)} примеров из Langfuse\n")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    counter = [0]

    tasks = [run_one(semaphore, item, system_prompt, counter) for item in items]
    results = await tqdm.gather(*tasks, desc=RUN_NAME)

    ok = [r for r in results if r.get("pred") != -1]
    errors = [r for r in results if r.get("pred") == -1]

    if ok:
        y_true = [LABEL_TO_INT.get(r["expected"], -1) for r in ok]
        y_pred = [r["pred"] for r in ok]
        valid = [(t, p) for t, p in zip(y_true, y_pred) if t != -1]
        y_true_v, y_pred_v = zip(*valid) if valid else ([], [])

        print(f"\n{'='*55}")
        print(f"Run: {RUN_NAME}")
        print(classification_report(
            y_true_v, y_pred_v,
            labels=[0, 1, 2],
            target_names=["No Fit", "Potential Fit", "Good Fit"],
            zero_division=0,
        ))
        f1 = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)
        print(f"F1 macro: {f1:.4f}")

        diffs = [abs(t - p) for t, p in zip(y_true_v, y_pred_v)]
        print(f"Большие ошибки (|diff|=2): {sum(d == 2 for d in diffs)}")
        print(f"Средние ошибки (|diff|=1): {sum(d == 1 for d in diffs)}")
        print(f"{'='*55}")

    if errors:
        print(f"\nОшибки ({len(errors)}/{len(items)}):")
        for e in errors[:5]:
            print(f"  {e['id']}: {e.get('error', '?')[:80]}")

    langfuse.flush()


if __name__ == "__main__":
    asyncio.run(main())
