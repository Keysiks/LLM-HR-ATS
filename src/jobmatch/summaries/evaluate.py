"""
Оценка prompt2-fewshot (без few-shots, только class) на суммаризированном датасете.

Запуск:
  PROVIDER=openrouter MODEL_NAME=google/gemini-2.0-flash-lite-001 \
  RUN_NAME=p2-nosys-summaries-gemini python -m jobmatch.summaries.evaluate
"""

import asyncio
import json
import os
import re
import random

import openai
from dotenv import load_dotenv
from langfuse import Langfuse
from sklearn.metrics import classification_report, f1_score
from tqdm.asyncio import tqdm

from jobmatch import config
from jobmatch.prompts.registry import _DEFAULTS

load_dotenv()

DATASET_NAME  = os.getenv("DATASET", "summaries-train")
RUN_NAME      = os.getenv("RUN_NAME", "p2-nosys-summaries-gemini")
PROVIDER      = os.getenv("PROVIDER", "openrouter")
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "25"))
N_SAMPLES     = int(os.getenv("N_SAMPLES", "500"))
RANDOM_SEED   = int(os.getenv("RANDOM_SEED", "42"))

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

_cfg  = _PROVIDER_CONFIG.get(PROVIDER, _PROVIDER_CONFIG["openrouter"])
MODEL = os.getenv("MODEL_NAME", _cfg["default_model"])

LABEL_TO_INT  = {"Good Fit": 2, "Potential Fit": 1, "No Fit": 0}
INT_TO_LABEL  = {v: k for k, v in LABEL_TO_INT.items()}
LABELS_ORDER  = ["No Fit", "Potential Fit", "Good Fit"]

_LABEL_NORMALIZE = {"good fit": "Good Fit", "potential fit": "Potential Fit", "no fit": "No Fit"}
_LABEL_ALIASES   = ("label", "class", "fit", "classification", "result", "decision", "verdict")
_JSON_FORMAT_EXAMPLE = '{"label": "Good Fit" | "Potential Fit" | "No Fit"}'

langfuse = Langfuse(
    public_key=config.LANGFUSE_PUBLIC_KEY,
    secret_key=config.LANGFUSE_SECRET_KEY,
    host=config.LANGFUSE_HOST,
)

client = config.lazy(lambda: openai.AsyncOpenAI(api_key=_cfg["api_key"],
    base_url=_cfg["base_url"],
    timeout=60,))
# Системный промпт из prompt2-fewshot (только system message, без few-shots)
# Меняем инструкцию: только label, без summary
_SYSTEM_PROMPT = _DEFAULTS["prompt2-fewshot"][0]["content"].replace(
    "Отвечай строго по схеме: label и summary (1-2 предложения на русском языке).",
    f'Отвечай строго JSON: {_JSON_FORMAT_EXAMPLE}. Только label, без summary.',
)

def _normalize_expected(v) -> str:
    """Нормализует expected: dict{"label":2} / int / str → canonical label string."""
    if isinstance(v, dict):
        v = v.get("label", v.get("class", v.get("fit", -1)))
    if isinstance(v, int) and v in INT_TO_LABEL:
        return INT_TO_LABEL[v]
    if isinstance(v, str) and v.isdigit() and int(v) in INT_TO_LABEL:
        return INT_TO_LABEL[int(v)]
    if isinstance(v, str):
        return _LABEL_NORMALIZE.get(v.lower().strip(), v)
    return str(v)


def _extract_label_value(data: dict) -> str:
    """Извлекает значение label из JSON-ответа модели."""
    if "name" in data and "value" in data and str(data["name"]).lower() in _LABEL_ALIASES:
        return str(data["value"])

    for key in _LABEL_ALIASES:
        if key in data:
            return str(data[key])

    for v in data.values():
        if isinstance(v, str) and v.lower().strip() in _LABEL_NORMALIZE:
            return v

    return ""


def _parse_label(content: str) -> int:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", content)
    data = json.loads(cleaned)
    if isinstance(data, list):
        data = data[0]
    if "example" in data and isinstance(data["example"], dict):
        data = data["example"]

    raw = _extract_label_value(data)
    if not raw:
        raise ValueError(f"label not found: {list(data.keys())}")

    label = _LABEL_NORMALIZE.get(raw.lower().strip(), raw)
    return LABEL_TO_INT[label]


# ─── Один семпл ──────────────────────────────────────────────────────────────

async def run_one(semaphore: asyncio.Semaphore, item) -> dict:
    async with semaphore:
        inp    = item.input
        resume = inp.get("resume") or inp.get("resume_text", "")
        job    = inp.get("job") or inp.get("job_description_text", "")
        expected = item.expected_output

        try:
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": (
                        f"## Описание вакансии\n{job}\n\n"
                        f"## Резюме кандидата\n{resume}\n\n"
                        'Верни JSON: {"label": "Good Fit" | "Potential Fit" | "No Fit"}'
                    )},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            pred_int = _parse_label(resp.choices[0].message.content)
            pred_str = INT_TO_LABEL[pred_int]
            exp_str  = _normalize_expected(expected)
            return {"id": item.id, "pred": pred_int, "pred_str": pred_str, "expected": exp_str}

        except Exception as exc:
            return {"id": item.id, "pred": -1, "error": str(exc),
                    "expected": _normalize_expected(expected)}


# ─── Точка входа ─────────────────────────────────────────────────────────────

async def main() -> None:
    print(f"Provider : {PROVIDER} | Model: {MODEL}")
    print(f"Run      : {RUN_NAME}")
    print(f"Dataset  : {DATASET_NAME} (sample={N_SAMPLES})")
    print(f"Threads  : {MAX_CONCURRENT}\n")

    dataset = langfuse.get_dataset(DATASET_NAME, fetch_items_page_size=100)
    all_items = dataset.items
    random.seed(RANDOM_SEED)
    items = random.sample(all_items, min(N_SAMPLES, len(all_items)))
    print(f"Загружено {len(all_items)} примеров, используем {len(items)}\n")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    tasks   = [run_one(semaphore, item) for item in items]
    results = await tqdm.gather(*tasks, desc=RUN_NAME)

    ok     = [r for r in results if r.get("pred") != -1]
    errors = [r for r in results if r.get("pred") == -1]

    if ok:
        y_true = [r["expected"] for r in ok]
        y_pred = [r["pred_str"] for r in ok]

        print(f"\n{'='*55}")
        print(f"Run: {RUN_NAME}")
        print(classification_report(y_true, y_pred, labels=LABELS_ORDER, zero_division=0))
        f1 = f1_score(y_true, y_pred, labels=LABELS_ORDER, average="macro", zero_division=0)
        print(f"F1 macro: {f1:.4f}")

        y_true_int = [LABEL_TO_INT.get(r["expected"], -1) for r in ok]
        y_pred_int = [r["pred"] for r in ok]
        diffs = [abs(t - p) for t, p in zip(y_true_int, y_pred_int) if t != -1]
        print(f"Большие ошибки (|diff|=2): {sum(d == 2 for d in diffs)}")
        print(f"Средние ошибки (|diff|=1): {sum(d == 1 for d in diffs)}")
        print(f"{'='*55}")

    if errors:
        print(f"\nОшибки ({len(errors)}/{len(results)}):")
        for e in errors[:5]:
            print(f"  {e['id']}: {e.get('error', '?')[:80]}")

    langfuse.flush()


if __name__ == "__main__":
    asyncio.run(main())
