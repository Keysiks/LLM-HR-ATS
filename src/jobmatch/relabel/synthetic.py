"""
Генерация синтетических резюме-саммари для каждой вакансии из summaries-train.

Для каждой вакансии генерируем 6 резюме:
  - 2 × Good Fit (label=2)
  - 2 × Potential Fit (label=1)
  - 2 × No Fit (label=0): 1 нерелевантное, 1 с критичным нюансом

Формат датасета:
  input={resume_text_summarized, job_description_summarized}, expected_output={label}

Запуск:
  python -m jobmatch.relabel.synthetic
  TARGET_DATASET=summaries-synthetic python -m jobmatch.relabel.synthetic
"""

import asyncio
import json
import os
import re
from pathlib import Path

import openai
from dotenv import load_dotenv
from langfuse import Langfuse
from tqdm.asyncio import tqdm

from jobmatch import config

load_dotenv()

SOURCE_DATASET = os.getenv("SOURCE_DATASET", "summaries-train")
TARGET_DATASET = os.getenv("TARGET_DATASET", "summaries-synthetic")
MODEL          = os.getenv("MODEL_NAME", "kimi-k2p6")
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "50"))
ERRORS_PATH    = Path("generate_synthetic_errors.jsonl")

langfuse = Langfuse(
    public_key=config.LANGFUSE_PUBLIC_KEY,
    secret_key=config.LANGFUSE_SECRET_KEY,
    host=config.LANGFUSE_HOST,
)

client = config.lazy(lambda: openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL,
    timeout=180,))
# ─── Промпт генерации ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
Ты HR-эксперт и составитель учебных данных. Твоя задача — генерировать реалистичные резюме-саммари кандидатов для заданной вакансии.

Классы соответствия кандидата:

GOOD FIT — кандидат подходит под вакансию, можно позвать на собеседование.
Специализация совпадает, ключевые навыки присутствуют. Небольшие пробелы в инструментах допустимы.

POTENTIAL FIT — есть недостатки в резюме, но можно рассмотреть в случае недостатка кандидатов.
Смежная роль, или та же роль но с пробелами: нехватка опыта, отсутствие ключевых технологий, смена домена.

NO FIT — данный кандидат абсолютно не релевантен к вакансии.
Два подтипа:
  • Нерелевантный: совершенно другая профессия/специализация, нет пересечений с вакансией.
  • С нюансом: кандидат технически подходящий, но есть критичное несоответствие —
    например, вакансия требует работу в офисе в Москве, а кандидат находится во Владивостоке
    и готов только к удалённой работе; или вакансия full-time, а кандидат ищет part-time;
    или требуется допуск к секретной информации, которого нет.

Формат резюме-саммари (3–5 предложений на русском языке):
— Текущая роль, специализация и сфера деятельности
— Ключевые навыки, технологии, инструменты
— Суммарный опыт работы (лет)
— Образование (кратко, если релевантно)
— При необходимости: локация, предпочтения по формату работы (офис/удалёнка), занятость

ВАЖНО:
— Все 6 резюме должны быть разными по профилю, имени, деталям — не шаблонными копиями
— Резюме должны звучать реалистично, как настоящие краткие профили кандидатов
— Для NO FIT с нюансом резюме должно выглядеть привлекательно, нюанс — единственная проблема\
"""

USER_TEMPLATE = """\
Вот саммари вакансии:
{job}

Сгенерируй 6 разных резюме-саммари кандидатов для этой вакансии. Верни строго в JSON:
{{
  "good_fit_1": "текст резюме-саммари",
  "good_fit_2": "текст резюме-саммари (другой профиль, другие детали)",
  "potential_fit_1": "текст резюме-саммари",
  "potential_fit_2": "текст резюме-саммари (другой тип пробела)",
  "no_fit_irrelevant": "текст резюме-саммари (совершенно другая профессия)",
  "no_fit_nuance": "текст резюме-саммари (технически подходящий, но критичный нюанс)"
}}\
"""

# ─── Константы для меток ─────────────────────────────────────────────────────

LABEL_NO_FIT = 0
LABEL_POTENTIAL_FIT = 1
LABEL_GOOD_FIT = 2

# ─── Маппинг ключей → (label_int, suffix) ────────────────────────────────────

RESUME_KEYS = [
    ("good_fit_1",      LABEL_GOOD_FIT, "gf1"),
    ("good_fit_2",      LABEL_GOOD_FIT, "gf2"),
    ("potential_fit_1", LABEL_POTENTIAL_FIT, "pf1"),
    ("potential_fit_2", LABEL_POTENTIAL_FIT, "pf2"),
    ("no_fit_irrelevant", LABEL_NO_FIT, "nf1"),
    ("no_fit_nuance",   LABEL_NO_FIT, "nf2"),
]

RESUME_SUFFIXES = [suffix for _, _, suffix in RESUME_KEYS]


# ─── Вспомогательные функции ──────────────────────────────────────────────────

def extract_job_description(item_input: dict) -> str:
    """Извлекает описание вакансии, проверяя несколько возможных полей."""
    return (
        item_input.get("job_description_summarized")
        or item_input.get("job")
        or item_input.get("job_description_text", "")
    )


# ─── Генерация ────────────────────────────────────────────────────────────────

async def generate_resumes(semaphore: asyncio.Semaphore, item_id: str, job: str) -> dict:
    async with semaphore:
        try:
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(job=job)},
                ],
                response_format={"type": "json_object"},
                temperature=0.8,
            )
            content = resp.choices[0].message.content
            cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", content)
            data = json.loads(cleaned)
            if isinstance(data, list):
                data = data[0]
            return {"id": item_id, "job": job, "resumes": data, "error": None}
        except Exception as exc:
            return {"id": item_id, "job": job, "resumes": {}, "error": str(exc)}


# ─── Загрузка в Langfuse ──────────────────────────────────────────────────────

def upload_items(generated: list[dict], existing_ids: set[str]) -> tuple[int, int]:
    uploaded = 0
    skipped  = 0
    for result in generated:
        if result["error"]:
            skipped += 1
            continue

        src_id = result["id"]
        job = result["job"]
        resumes = result.get("resumes", {})

        for key, label_int, suffix in RESUME_KEYS:
            resume_text = resumes.get(key, "")
            new_id = f"{src_id}_{suffix}"

            if not resume_text or new_id in existing_ids:
                skipped += 1
                continue

            try:
                langfuse.create_dataset_item(
                    dataset_name=TARGET_DATASET,
                    id=new_id,
                    input={"resume_text_summarized": resume_text, "job_description_summarized": job},
                    expected_output={"label": label_int},
                )
                uploaded += 1
            except Exception as exc:
                print(f"  Upload error {new_id}: {exc}")
                skipped += 1

    return uploaded, skipped


# ─── Точка входа ─────────────────────────────────────────────────────────────

async def main() -> None:
    print(f"Source : {SOURCE_DATASET}")
    print(f"Target : {TARGET_DATASET}")
    print(f"Model  : {MODEL} | Потоки: {MAX_CONCURRENT}\n")

    print(f"Загрузка {SOURCE_DATASET}...")
    src_ds = langfuse.get_dataset(SOURCE_DATASET, fetch_items_page_size=100)
    src_items = src_ds.items
    print(f"Источник: {len(src_items)} items")

    try:
        langfuse.create_dataset(
            name=TARGET_DATASET,
            description=f"Синтетические резюме-саммари, сгенерированные из {SOURCE_DATASET}. 6 резюме на вакансию (2 GF, 2 PF, 2 NF).",
        )
        print(f"Датасет '{TARGET_DATASET}' создан")
    except Exception:
        print(f"Датасет '{TARGET_DATASET}' уже существует")

    # Загружаем уже существующие ID
    try:
        tgt_ds = langfuse.get_dataset(TARGET_DATASET, fetch_items_page_size=100)
        existing_ids = {item.id for item in tgt_ds.items}
        print(f"Уже загружено: {len(existing_ids)} items")
    except Exception:
        existing_ids = set()

    to_process = [
        item for item in src_items
        if not all(f"{item.id}_{s}" in existing_ids for s in RESUME_SUFFIXES)
    ]

    print(f"Нужно обработать: {len(to_process)} вакансий\n")

    if not to_process:
        print("Все вакансии уже обработаны.")
        return

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    tasks = [
        generate_resumes(semaphore, item.id, extract_job_description(item.input))
        for item in to_process
    ]
    results = await tqdm.gather(*tasks, desc="Генерация резюме")

    errors = [r for r in results if r["error"]]
    if errors:
        with ERRORS_PATH.open("w", encoding="utf-8") as f:
            for e in errors:
                f.write(json.dumps({"id": e["id"], "error": e["error"]}, ensure_ascii=False) + "\n")
        print(f"\nОшибок генерации: {len(errors)} → {ERRORS_PATH}")

    print(f"\nЗагрузка в Langfuse '{TARGET_DATASET}'...")
    uploaded, skipped = upload_items(results, existing_ids)

    print(f"\n{'='*55}")
    print(f"Обработано вакансий : {len(to_process)}")
    print(f"Загружено items     : {uploaded}")
    print(f"Пропущено/ошибок    : {skipped}")
    print(f"Ожидалось           : {len(to_process) * 6}")
    print(f"{'='*55}")

    langfuse.flush()


if __name__ == "__main__":
    asyncio.run(main())
