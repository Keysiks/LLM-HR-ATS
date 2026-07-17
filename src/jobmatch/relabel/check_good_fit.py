"""
Проверка Good Fit лейблов через kimi-k2p6.

Подход: кими получает резюме + вакансию + лейбл "Good Fit"
и должна сказать — согласна или нет, и если нет — предложить правильный лейбл.

Запуск: python -m jobmatch.relabel.check_good_fit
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
OUT_PATH       = Path("check_good_fit_results.csv")

_LABEL_NORM = {"good fit": "Good Fit", "potential fit": "Potential Fit", "no fit": "No Fit"}

SYSTEM_PROMPT = """\
Ты опытный HR-рекрутер. Тебе дадут описание вакансии, резюме кандидата и вердикт коллеги-рекрутера.
Твоя задача — проверить вердикт и сказать: согласен или нет.

ВАЖНО — вердикт рекрутера скорее всего правильный. Не соглашайся с ним ТОЛЬКО если есть явное, очевидное несоответствие.

Good Fit — это широкое понятие:
• Та же профессия или специализация — даже если инструменты, домен или стек отличаются
• Java-разработчик → Python-разработчик = Good Fit
• Бухгалтер → бухгалтер другой отрасли = Good Fit
• QA с автоматизацией → Software Developer = Good Fit
• Разрыв опыта до 3-4 лет при совпадающей специализации — допустимо
• Отсутствие 1-2 конкретных инструментов при совпадении роли — НЕ повод снижать

НЕ соглашайся с Good Fit только если:
• Профессии принципиально разные (бухгалтер → ML Engineer, водитель → разработчик)
• Кандидат вообще не имеет опыта в нужной области

Ответь строго в JSON:
{
  "agree": true | false,
  "correct_label": "Good Fit" | "Potential Fit" | "No Fit",
  "reasoning": "1-2 предложения"
}
Если согласен — correct_label = "Good Fit".\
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

    raw_label = data.get("correct_label") or data.get("label", "")
    correct_label = _LABEL_NORM.get(str(raw_label).lower().strip(), raw_label)

    reasoning = data.get("reasoning") or data.get("reason") or data.get("summary", "")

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
                        f"## Вердикт рекрутера\nGood Fit\n\n"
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


def _print_stats(df_results: pd.DataFrame, disagree: pd.DataFrame, out_path: Path) -> None:
    ok = df_results[df_results["error"] == ""]
    errors = df_results[df_results["error"] != ""]
    agree = ok[ok["agree"] == True]
    unclear = ok[ok["agree"].isna()]

    print(f"\n{'='*55}")
    print(f"Всего: {len(df_results)} | Ошибок: {len(errors)} | Неясно: {len(unclear)}")
    print(f"Согласен с Good Fit : {len(agree)}")
    print(f"Не согласен         : {len(disagree)}")

    if not disagree.empty:
        counts = Counter(disagree["correct_label"])
        for lbl, cnt in counts.most_common():
            print(f"  → {lbl}: {cnt}")

        print(f"\nПримеры несогласий ({min(20, len(disagree))} из {len(disagree)}):")
        for _, r in disagree.head(20).iterrows():
            print(f"  {r['id']:15}  → {r['correct_label']:<16}  {r['reasoning'][:80]}")
        if len(disagree) > 20:
            print(f"  ... и ещё {len(disagree)-20}. Все в {out_path}")

    print(f"{'='*55}")
    print(f"\nРезультаты → {out_path}")


async def main() -> None:
    df = pd.read_csv("data/train.csv")
    gf = df[df["label"] == "Good Fit"].reset_index(drop=True)
    print(f"Good Fit примеров: {len(gf)}")
    print(f"Model: {MODEL} | Потоки: {MAX_CONCURRENT}\n")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    tasks     = [evaluate(semaphore, row) for _, row in gf.iterrows()]
    results   = await tqdm.gather(*tasks, desc="Проверка Good Fit")

    df_results = pd.DataFrame(results)
    df_results.to_csv(OUT_PATH, index=False)

    ok = df_results[df_results["error"] == ""]
    disagree = ok[ok["agree"] == False]

    _print_stats(df_results, disagree, OUT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
