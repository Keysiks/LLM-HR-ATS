"""
Проверка No Fit лейблов через kimi-k2p6.
Находит пары где kimi считает что правильный лейбл — Good Fit.

Запуск: python -m jobmatch.relabel.check_no_fit
"""

import asyncio
import json
import re
from collections import Counter
from pathlib import Path

import openai
import pandas as pd
from dotenv import load_dotenv
from tqdm.asyncio import tqdm

from jobmatch import config

load_dotenv()

MODEL          = "kimi-k2p6"
MAX_CONCURRENT = 50
OUT_PATH       = Path("check_no_fit_results.csv")

_LABEL_NORM = {"good fit": "Good Fit", "potential fit": "Potential Fit", "no fit": "No Fit"}

SYSTEM_PROMPT = """\
Ты опытный HR-рекрутер. Тебе дадут описание вакансии, резюме кандидата и вердикт коллеги-рекрутера.
Твоя задача — проверить вердикт и сказать: согласен или нет.

ВАЖНО — вердикт рекрутера скорее всего правильный. Не соглашайся с ним ТОЛЬКО если есть явное, очевидное несоответствие.

No Fit — это когда:
• Профессии принципиально разные (бухгалтер → ML Engineer, водитель → разработчик)
• Кандидат вообще не имеет опыта в нужной области

НЕ соглашайся с No Fit (предлагай Good Fit) только если:
• Та же профессия/специализация — даже если инструменты или домен отличаются
• Java-разработчик → Python-разработчик = Good Fit
• Бухгалтер → бухгалтер другой отрасли = Good Fit
• QA с автоматизацией → Software Developer = Good Fit
• Разрыв опыта до 3-4 лет при совпадающей специализации — допустимо

Ответь строго в JSON:
{
  "agree": true | false,
  "correct_label": "Good Fit" | "Potential Fit" | "No Fit",
  "reasoning": "1-2 предложения"
}
Если согласен — correct_label = "No Fit".\
"""

client = config.lazy(lambda: openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL,
    timeout=120,))
def _parse_response(content: str) -> dict:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", content)
    data = json.loads(cleaned)
    if isinstance(data, list):
        data = data[0]

    agree = data.get("agree", None)
    if isinstance(agree, str):
        agree = agree.lower() in ("true", "yes", "да", "1")

    raw_label = data.get("correct_label", data.get("label", ""))
    correct_label = _LABEL_NORM.get(str(raw_label).lower().strip(), raw_label)
    reasoning = data.get("reasoning", data.get("reason", data.get("summary", "")))

    return {"agree": agree, "correct_label": correct_label, "reasoning": str(reasoning)}


async def evaluate(semaphore: asyncio.Semaphore, row: pd.Series) -> dict:
    async with semaphore:
        sid    = str(row["id"])
        resume = str(row["resume_text"])
        job    = str(row["job_description_text"])
        try:
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": (
                        f"## Описание вакансии\n{job}\n\n"
                        f"## Резюме кандидата\n{resume}\n\n"
                        f"## Вердикт рекрутера\nNo Fit\n\n"
                        "Согласен ли ты с этим вердиктом?"
                    )},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            parsed = _parse_response(resp.choices[0].message.content)
            return {"id": sid, **parsed, "error": ""}
        except Exception as exc:
            return {"id": sid, "agree": None, "correct_label": "ERROR",
                    "reasoning": "", "error": str(exc)[:120]}


async def main() -> None:
    df = pd.read_csv("data/train.csv")
    nf = df[df["label"] == "No Fit"].reset_index(drop=True)
    print(f"No Fit примеров: {len(nf)}")
    print(f"Model: {MODEL} | Потоки: {MAX_CONCURRENT}\n")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    tasks     = [evaluate(semaphore, row) for _, row in nf.iterrows()]
    results   = await tqdm.gather(*tasks, desc="Проверка No Fit")

    df_results = pd.DataFrame(results)
    df_results.to_csv(OUT_PATH, index=False)

    has_no_error = df_results["error"].isna() | (df_results["error"] == "")
    ok       = df_results[has_no_error]
    errors   = df_results[~has_no_error]
    agree    = ok[ok["agree"] == True]
    disagree = ok[ok["agree"] == False]

    print(f"\n{'='*55}")
    print(f"Всего: {len(df_results)} | Ошибок: {len(errors)}")
    print(f"Согласен с No Fit : {len(agree)}")
    print(f"Не согласен       : {len(disagree)}")
    counts = Counter(disagree["correct_label"])
    for lbl, cnt in counts.most_common():
        print(f"  → {lbl}: {cnt}")
    print(f"{'='*55}")
    print(f"\nРезультаты → {OUT_PATH}")

    to_good = disagree[disagree["correct_label"] == "Good Fit"]

    strong_keywords = [
        'та же', 'та же специализация', 'та же профессия', 'совпадает',
        'тот же', 'аналогичн', 'идентичн', 'соответствует',
        'same', 'relevant', 'matching',
    ]
    confident = to_good[to_good["reasoning"].str.lower().str.contains(
        "|".join(strong_keywords), na=False
    )]

    print(f"\nПредлагает Good Fit всего: {len(to_good)}")
    print(f"С уверенным обоснованием : {len(confident)}")

    with open("relabel_to_goodfit.txt", "w") as f:
        for sid in confident["id"]:
            f.write(sid + "\n")
    print(f"Записано → relabel_to_goodfit.txt")

    print(f"\nПримеры (первые 20):")
    for _, r in confident.head(20).iterrows():
        print(f"  {r['id']:15} | {r['reasoning'][:100]}")


if __name__ == "__main__":
    asyncio.run(main())
