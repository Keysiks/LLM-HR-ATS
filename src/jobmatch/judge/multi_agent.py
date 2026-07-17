"""
Мультиагентный LLM Judge на data/test_raw_corrected.csv.

Режимы:
  single (default) — 1 API-вызов на сэмпл, оценивает все критерии + класс сразу.
  multi            — оригинальная архитектура: 4 субагента параллельно + главный агент.

Использование:
    python -m jobmatch.judge.multi_agent                          # single, concurrency=30
    python -m jobmatch.judge.multi_agent --mode multi             # оригинальная схема 5 вызовов
    python -m jobmatch.judge.multi_agent --concurrency 50
    python -m jobmatch.judge.multi_agent --output results/my.jsonl
"""

import argparse
import asyncio
import functools
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from jobmatch import config
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

load_dotenv(Path(__file__).parent / ".env")

# ---------------------------------------------------------------------------
# Пути и конфиг
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "test_raw_corrected.csv"
DEFAULT_OUTPUT = (
    ROOT / "baselines" / "llm_judge" / "results" / "test_multi_agent_yandex.jsonl"
)

YANDEX_KEY    = config.YANDEX_KEY
YANDEX_FOLDER = os.getenv("YANDEX_CLOUD_FOLDER", "")
YANDEX_MODEL  = os.getenv("YANDEX_CLOUD_MODEL", "qwen3.6-35b-a3b/latest")
YANDEX_BASE_URL = os.getenv("YANDEX_API_URL", "https://llm.api.cloud.yandex.net/v1")
# YANDEX_API_MODEL позволяет передать полный ID модели напрямую (приоритет над FOLDER+MODEL)
FULL_MODEL = os.getenv("YANDEX_API_MODEL") or f"gpt://{YANDEX_FOLDER}/{YANDEX_MODEL}"

# Параллелизм и лимиты токенов
# Qwen3 — thinking-модель: генерирует внутренние рассуждения перед ответом.
# Thinking-токены идут в счёт max_output_tokens, поэтому лимиты с запасом.
# Итого на сэмпл (multi): 4096×4 + 2048 ≈ 18 500 vs оригинальных 8000×5 = 40 000 → 2× экономия.
# + concurrency 20 vs 10 → суммарно ~4× быстрее оригинала.
MAX_CONCURRENT     = int(os.getenv("MAX_CONCURRENT_MA", "20"))
MAX_TOKENS_SINGLE  = int(os.getenv("MAX_TOKENS_SINGLE",  "6144")) # thinking + 5–6 строк
MAX_TOKENS_SUB     = int(os.getenv("MAX_TOKENS_SUB",     "4096")) # thinking + 1 строка
MAX_TOKENS_MAIN    = int(os.getenv("MAX_TOKENS_MAIN",     "2048")) # thinking + 3 слова
MAX_RETRIES = 3

LABEL_MAP = {"Good Fit": 2, "Potential Fit": 1, "No Fit": 0}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}
_SORTED_LABEL_KEYS = sorted(LABEL_MAP.items(), key=lambda x: -len(x[0]))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Промпты
# ---------------------------------------------------------------------------

# ── Single-call: всё в одном запросе ────────────────────────────────────────
COMBINED_SYSTEM = """\
Ты — технический hiring manager с опытом найма senior-инженеров.
Тебе даётся резюме и вакансия. Оцени соответствие по критериям, затем выведи класс.

═══ РЕЖИМ ОЦЕНКИ: HIRING MANAGER ═══
• НЕ делай reject только из-за несовпадения конкретных технологий — ищи transferable skills
• Смежный стек частично релевантен: React/Vue → Angular, iOS lead → frontend, backend → API/integration
• Ключевые слова ≤ 40% веса. Глубина опыта, масштаб систем, архитектура ≥ 60%
• Игнорируй год резюме/вакансии — оценивай совпадение навыков, не дату
• Не дискриминируй по устаревшим технологиям (резюме/вакансии 2012–2025)
• Опирайся только на технологии, напрямую указанные в вакансии

[Стек] 0–40:
  36–40 │ ≥80% технологий совпадают; применялись в production
  28–35 │ 60–79% совпадение; смежный стек (React↔Vue, FastAPI↔Django)
  18–27 │ 40–59% совпадение; другая парадигма, но схожая глубина
   8–17 │ <40% совпадение; базовые навыки, стек кардинально другой
    0–7 │ Стек не пересекается, нет transferable skills

[Опыт] 0–30:
  26–30 │ Опыт ≥ требуемого + крупные системы (нагрузки, distributed, команды 10+)
  20–25 │ Нехватка до 2 лет ИЛИ глубина чуть меньше, масштаб внушает доверие
  13–19 │ Нехватка 2–4 лет ИЛИ только небольшие команды без архитектурных решений
   6–12 │ Нехватка 4+ лет ИЛИ опыт поверхностный, нет системного мышления
    0–5 │ Junior/Middle претендует на Senior, или опыт полностью нерелевантен

[Leadership] 0–20 — ТОЛЬКО если вакансия явно требует (team lead, tech lead, ownership, менторство):
  Если НЕ требует → пропусти это измерение (не включай в сумму и максимум).
  17–20 │ Официальная роль Team/Tech Lead, команда ≥3 чел., full ownership, менторство
  12–16 │ Tech lead без прямого управления ИЛИ lead в небольшой команде
   6–11 │ Informal leadership: менторство, code review, без официальной роли
    1–5 │ Единичные лидерские эпизоды без деталей
      0 │ Нет лидерства, а вакансия явно требует

[Домен] 0–10 — ТОЛЬКО если вакансия явно указывает конкретный бизнес-домен:
  Если домен НЕ указан → пропусти это измерение (не включай в сумму и максимум).
   9–10 │ Прямой опыт в той же индустрии
    6–8 │ Смежная индустрия или похожий тип продукта
    3–5 │ Общий tech опыт, домен не совпадает, но нет противопоказаний
    1–2 │ Другой домен с точечными пересечениями
      0 │ Полностью другой домен, и он критичен

═══ ОПРЕДЕЛЕНИЯ КЛАССОВ ═══
• Good Fit      — уверенный найм: кандидат закрывает основные требования прямо сейчас, пробелы минимальны.
• Potential Fit — есть один конкретный пробел: стек смежный но не совпадает напрямую, ИЛИ опыта
                  на 2+ года меньше требуемого, ИЛИ не хватает нужного масштаба систем.
                  Кандидат выйдет на уровень за 2–4 месяца.
• No Fit        — кандидат не соответствует ключевым требованиям вакансии.

Если сомневаешься между Good Fit и Potential Fit — выбирай Potential Fit.
Если сомневаешься между Potential Fit и No Fit — выбирай Potential Fit.

═══ НОРМИРОВКА ═══
Активные измерения → максимум M:
  Стек+Опыт+Leadership+Домен → 100 │ Good Fit ≥72, Potential Fit 50–74, No Fit <50
  Стек+Опыт+Leadership       →  90 │ Good Fit ≥66, Potential Fit 45–67, No Fit <45
  Стек+Опыт+Домен            →  80 │ Good Fit ≥58, Potential Fit 40–59, No Fit <40
  Стек+Опыт                  →  70 │ Good Fit ≥51, Potential Fit 35–52, No Fit <35

═══ ФОРМАТ ОТВЕТА (строго, без лишних строк) ═══
Стек: X/40 — <причина одним предложением>
Опыт: X/30 — <причина одним предложением>
Leadership: неприменимо   ← если не требуется, иначе: Leadership: X/20 — <причина>
Домен: неприменимо        ← если не указан, иначе: Домен: X/10 — <причина>
Итого: X/M
Класс: Good Fit | Potential Fit | No Fit"""

# ── Multi-call: отдельные промпты субагентов ────────────────────────────────
STACK_SYSTEM = """\
Ты — технический hiring manager. Тебе даётся резюме и вакансия.
Оцени ТОЛЬКО соответствие технического стека требованиям вакансии.

• НЕ делай reject только из-за несовпадения конкретных технологий — ищи transferable skills
• Смежный стек частично релевантен: React/Vue → Angular, iOS lead → frontend, backend → API
• Ключевые слова ≤ 40% веса. Глубина применения ≥ 60%
• Опирайся только на технологии, напрямую указанные в вакансии

[Стек] 0–40:
  36–40 │ ≥80% технологий совпадают; применялись в production
  28–35 │ 60–79% совпадение; смежный стек (React↔Vue, FastAPI↔Django, Postgres↔MySQL)
  18–27 │ 40–59% совпадение; другая парадигма, но схожая инженерная глубина
   8–17 │ <40% совпадение; базовые навыки, стек кардинально другой
    0–7 │ Стек не пересекается, нет transferable skills

ФОРМАТ ОТВЕТА — строго одна строка:
Стек: X/40 — <причина одним предложением>"""

EXPERIENCE_SYSTEM = """\
Ты — технический hiring manager. Тебе даётся резюме и вакансия.
Оцени ТОЛЬКО релевантность и глубину опыта кандидата.

• Игнорируй год резюме/вакансии — оценивай навыки, не дату
• Не дискриминируй по устаревшим технологиям (резюме/вакансии 2012–2025)
• Задай себе вопрос: «Может ли этот человек выйти на нужный уровень за 1–3 месяца?»

[Опыт] 0–30:
  26–30 │ Опыт ≥ требуемого + крупные системы (нагрузки, distributed, команды 10+)
  20–25 │ Нехватка до 2 лет ИЛИ глубина чуть меньше, масштаб внушает доверие
  13–19 │ Нехватка 2–4 лет ИЛИ только небольшие команды без архитектурных решений
   6–12 │ Нехватка 4+ лет ИЛИ поверхностный, нет системного мышления
    0–5 │ Junior/Middle претендует на Senior, или опыт полностью нерелевантен

ФОРМАТ ОТВЕТА — строго одна строка:
Опыт: X/30 — <причина одним предложением>"""

LEADERSHIP_SYSTEM = """\
Ты — технический hiring manager. Тебе даётся резюме и вакансия.
Оцени измерение Leadership.

ШАГ 1. Явно ли вакансия требует лидерства? (team lead, tech lead, ownership, менторство, управление командой)
Если НЕТ → выведи единственную строку: Leadership: неприменимо

ШАГ 2. Если требует:
  17–20 │ Официальная роль Team/Tech Lead, команда ≥3 чел., full ownership, менторство
  12–16 │ Tech lead без прямого управления ИЛИ lead в небольшой команде
   6–11 │ Informal leadership: менторство, code review, без роли
    1–5 │ Единичные эпизоды без деталей
      0 │ Нет лидерства, а вакансия требует

ФОРМАТ ОТВЕТА — строго одна строка:
Leadership: неприменимо   ИЛИ   Leadership: X/20 — <причина одним предложением>"""

DOMAIN_SYSTEM = """\
Ты — технический hiring manager. Тебе даётся резюме и вакансия.
Оцени измерение Домен.

ШАГ 1. Явно ли вакансия указывает конкретный бизнес-домен? (финтех, геймдев, медтех, e-commerce, edtech…)
Если НЕТ → выведи единственную строку: Домен: неприменимо

ШАГ 2. Если домен указан:
   9–10 │ Прямой опыт в той же индустрии; знает специфику, регуляторику
    6–8 │ Смежная индустрия или похожий тип продукта (B2B SaaS → другой B2B SaaS)
    3–5 │ Общий tech опыт, домен не совпадает, но нет противопоказаний
    1–2 │ Другой домен с точечными пересечениями
      0 │ Полностью другой домен, и он критичен

ФОРМАТ ОТВЕТА — строго одна строка:
Домен: неприменимо   ИЛИ   Домен: X/10 — <причина одним предложением>"""

MAIN_SYSTEM = """\
Ты — технический hiring manager. Тебе даются результаты оценки кандидата.
Прими итоговое решение.

ОПРЕДЕЛЕНИЯ:
• Good Fit      — уверенный найм: кандидат закрывает основные требования прямо сейчас, пробелы минимальны.
• Potential Fit — есть один конкретный пробел: стек смежный но не совпадает напрямую, ИЛИ опыта
                  на 2+ года меньше требуемого, ИЛИ не хватает нужного масштаба систем.
                  Кандидат выйдет на уровень за 2–4 месяца.
• No Fit        — не соответствует ключевым требованиям вакансии.

Если сомневаешься между Good Fit и Potential Fit — выбирай Potential Fit.
Если сомневаешься между Potential Fit и No Fit — выбирай Potential Fit.

ПОРОГИ (активные измерения → максимум M):
  Стек+Опыт+Leadership+Домен → 100 │ Good Fit ≥75, Potential Fit 40–74, No Fit <40
  Стек+Опыт+Leadership       →  90 │ Good Fit ≥68, Potential Fit 36–67, No Fit <36
  Стек+Опыт+Домен            →  80 │ Good Fit ≥60, Potential Fit 32–59, No Fit <32
  Стек+Опыт                  →  70 │ Good Fit ≥53, Potential Fit 28–52, No Fit <28

Выведи ТОЛЬКО одно из трёх — без пояснений:
Good Fit
Potential Fit
No Fit"""

# ---------------------------------------------------------------------------
# Структура результата субагента
# ---------------------------------------------------------------------------

@dataclass
class SubScore:
    applicable: bool        # False = измерение неприменимо к этой вакансии
    score: int | None       # балл (None = неприменимо или ошибка парсинга)
    raw: str                # сырой текст ответа агента


# ---------------------------------------------------------------------------
# Парсинг ответов
# ---------------------------------------------------------------------------

_SCORE_PATTERNS = {
    "stack":      (r"Стек:\s*(\d+)/40",      "Stack",      False),
    "experience": (r"Опыт:\s*(\d+)/30",      "Experience", False),
    "leadership": (r"Leadership:\s*(\d+)/20", "Leadership", True),
    "domain":     (r"Домен:\s*(\d+)/10",     "Domain",     True),
}


def _parse_score(text: str, pattern: str, label: str, is_optional: bool = False) -> SubScore:
    """Парсит оценку из текста ответа агента."""
    if is_optional and re.search(r"неприменимо", text, re.IGNORECASE):
        return SubScore(applicable=False, score=None, raw=text.strip())
    m = re.search(pattern, text, re.IGNORECASE)
    if m:
        return SubScore(applicable=True, score=int(m.group(1)), raw=text.strip())
    logger.warning("%s parse failed: %s", label, text[:120])
    return SubScore(applicable=True, score=None, raw=text.strip())


# Создание парсеров из _SCORE_PATTERNS
parse_stack      = functools.partial(_parse_score, *_SCORE_PATTERNS["stack"])
parse_experience = functools.partial(_parse_score, *_SCORE_PATTERNS["experience"])
parse_leadership = functools.partial(_parse_score, *_SCORE_PATTERNS["leadership"])
parse_domain     = functools.partial(_parse_score, *_SCORE_PATTERNS["domain"])


def parse_final_label(text: str) -> int:
    """Парсит финальный лейбл из ответа модели."""
    text_lower = text.lower()
    for label_str, label_int in _SORTED_LABEL_KEYS:
        if label_str.lower() in text_lower:
            return label_int
    logger.warning("Final label parse failed: %s", text[:120])
    return -1


# ---------------------------------------------------------------------------
# Вызов одного агента
# ---------------------------------------------------------------------------

async def call_agent(
    client: OpenAI,
    semaphore: asyncio.Semaphore,
    system_prompt: str,
    user_message: str,
    max_output_tokens: int = MAX_TOKENS_SINGLE,
) -> str:
    """Chat Completions API — требует только ai.languageModels.user (не ai.assistants.editor).

    Retry + exponential backoff при ошибках/rate-limit.
    Qwen3 — thinking-модель: лимиты токенов включают thinking + фактический ответ.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_message},
    ]

    for attempt in range(MAX_RETRIES + 1):
        async with semaphore:
            try:
                response = await asyncio.to_thread(
                    functools.partial(
                        client.chat.completions.create,
                        model=FULL_MODEL,
                        temperature=0.0,
                        messages=messages,
                        max_tokens=max_output_tokens,
                    )
                )
                content = response.choices[0].message.content
                if content is None:
                    # Thinking поглотил все токены, content пустой
                    logger.warning("content=None (thinking exhausted %d tokens), retrying", max_output_tokens)
                    continue
                return content

            except Exception as exc:
                logger.error("API error (attempt %d): %s", attempt + 1, exc)
                if attempt == MAX_RETRIES:
                    return f"ERROR: {exc}"

        if attempt < MAX_RETRIES:
            await asyncio.sleep(2.0 * (2 ** attempt))  # 2s → 4s → 8s

    return ""


# ---------------------------------------------------------------------------
# Ввод для главного агента (multi-mode)
# ---------------------------------------------------------------------------

def format_main_input(stack: SubScore, exp: SubScore, lead: SubScore, domain: SubScore) -> str:
    """Форматирует результаты субагентов для главного агента."""
    def _fmt_score(sub: SubScore, label: str) -> str:
        if sub.raw and not sub.raw.startswith("ERROR"):
            return sub.raw
        return f"{label}: {'неприменимо' if not sub.applicable else '(ошибка оценки)'}"

    return "\n".join([
        "Результаты оценки по измерениям:",
        _fmt_score(stack, "Стек"),
        _fmt_score(exp, "Опыт"),
        _fmt_score(lead, "Leadership"),
        _fmt_score(domain, "Домен"),
    ])


# ---------------------------------------------------------------------------
# Обработка одного сэмпла — SINGLE MODE (1 API-вызов)
# ---------------------------------------------------------------------------

async def process_sample_single(
    client: OpenAI,
    semaphore: asyncio.Semaphore,
    sample: dict,
) -> dict:
    """Один API-вызов: модель оценивает все критерии и выдаёт класс."""
    user_msg = _format_sample_input(sample)
    raw = await call_agent(
        client, semaphore, COMBINED_SYSTEM, user_msg,
        max_output_tokens=MAX_TOKENS_SINGLE,
    )
    sub_score_dict = asdict(SubScore(applicable=True, score=None, raw=raw))
    return _build_result(sample, None, None, None, None, raw, single_mode=True, raw_sub_score=sub_score_dict)


# ---------------------------------------------------------------------------
# Обработка одного сэмпла — MULTI MODE (5 API-вызовов)
# ---------------------------------------------------------------------------

async def process_sample_multi(
    client: OpenAI,
    semaphore: asyncio.Semaphore,
    sample: dict,
) -> dict:
    """Оригинальная схема: 4 субагента параллельно + главный агент."""
    user_msg = _format_sample_input(sample)

    # 4 субагента параллельно
    stack_raw, exp_raw, lead_raw, domain_raw = await asyncio.gather(
        call_agent(client, semaphore, STACK_SYSTEM,      user_msg, MAX_TOKENS_SUB),
        call_agent(client, semaphore, EXPERIENCE_SYSTEM, user_msg, MAX_TOKENS_SUB),
        call_agent(client, semaphore, LEADERSHIP_SYSTEM, user_msg, MAX_TOKENS_SUB),
        call_agent(client, semaphore, DOMAIN_SYSTEM,     user_msg, MAX_TOKENS_SUB),
    )

    stack  = parse_stack(stack_raw)
    exp    = parse_experience(exp_raw)
    lead   = parse_leadership(lead_raw)
    domain = parse_domain(domain_raw)
    main_input = format_main_input(stack, exp, lead, domain)
    main_raw   = await call_agent(
        client, semaphore, MAIN_SYSTEM, main_input,
        max_output_tokens=MAX_TOKENS_MAIN,
    )

    return _build_result(sample, stack, exp, lead, domain, main_raw, single_mode=False)


def _format_sample_input(sample: dict) -> str:
    """Форматирует резюме и вакансию для отправки агенту."""
    resume = str(sample["resume_text"]).strip()
    job    = str(sample["job_description_text"]).strip()
    return f"=== РЕЗЮМЕ ===\n{resume}\n\n=== ВАКАНСИЯ ===\n{job}"


def _build_result(
    sample: dict,
    stack: SubScore | None,
    exp: SubScore | None,
    lead: SubScore | None,
    domain: SubScore | None,
    main_raw: str,
    single_mode: bool = False,
    raw_sub_score: dict | None = None,
) -> dict:
    """Строит результат с распарсенными оценками."""
    label_pred = parse_final_label(main_raw)

    base = {
        "id":            sample["id"],
        "label_true":    int(sample["label"]),
        "label_pred":    label_pred,
        "main_response": main_raw,
    }

    if single_mode:
        # Все измерения получают одинаковый ответ
        base.update({
            "stack":      raw_sub_score,
            "experience": raw_sub_score,
            "leadership": raw_sub_score,
            "domain":     raw_sub_score,
        })
    else:
        # Multi-mode: каждое измерение имеет свой результат
        base.update({
            "stack":      asdict(stack),
            "experience": asdict(exp),
            "leadership": asdict(lead),
            "domain":     asdict(domain),
        })

    return base


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def print_metrics(y_true: list[int], y_pred: list[int]) -> None:
    labels_order = sorted(LABEL_MAP.values())
    label_names  = [LABEL_NAMES[i] for i in labels_order]

    print(f"\nF1 macro={f1_score(y_true, y_pred, labels=labels_order, average='macro', zero_division=0):.4f}")
    print()
    print(classification_report(y_true, y_pred, labels=labels_order, target_names=label_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    print("── Confusion matrix (rows=true, cols=pred) ──")
    header = f"{'':18s}" + "".join(f"{n:>16s}" for n in label_names) + "  ← predicted"
    print(header)
    for i, row_name in enumerate(label_names):
        row = "".join(f"{cm[i, j]:>16d}" for j in range(len(labels_order)))
        print(f"  {row_name:<16s}{row}")

    print("\n── Error flow (true → pred, top misclassifications) ──")
    errors = []
    for i, tn in enumerate(label_names):
        total = cm[i].sum()
        for j, pn in enumerate(label_names):
            if i != j and cm[i, j] > 0:
                errors.append((cm[i, j], tn, pn, cm[i, j] / total * 100))
    for count, tn, pn, pct in sorted(errors, reverse=True)[:10]:
        print(f"  {tn:<16s} → {pn:<16s}: {count:>4d}  ({pct:.0f}% of true {tn})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main(output_path: Path, concurrency: int, mode: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_FILE)
    samples = df[["id", "resume_text", "job_description_text", "label"]].to_dict("records")

    # Resume-friendly: пропускаем уже успешно обработанные
    done: dict[str, dict] = {}
    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        if r.get("label_pred", -1) != -1:
                            done[str(r["id"])] = r
                    except Exception:
                        pass

    pending = [s for s in samples if str(s["id"]) not in done]

    calls_per_sample = 1 if mode == "single" else 5
    total_api_calls  = len(pending) * calls_per_sample

    tokens_info = (
        f"max_tokens={MAX_TOKENS_SINGLE} (один вызов без thinking)"
        if mode == "single"
        else f"max_tokens=sub:{MAX_TOKENS_SUB}×4, main:{MAX_TOKENS_MAIN} (без thinking)"
    )

    print(f"Режим        : {mode}  ({calls_per_sample} API-вызов(ов) на сэмпл)")
    print(f"Модель       : {FULL_MODEL}")
    print(f"Датасет      : {DATA_FILE.name}  ({len(samples)} строк)")
    print(f"Токены       : {tokens_info}")
    print(f"Готово       : {len(done)},  осталось: {len(pending)}")
    print(f"API-вызовов  : ~{total_api_calls}  (concurrency={concurrency})")

    process_fn = process_sample_single if mode == "single" else process_sample_multi

    if pending:
        client    = OpenAI(
            api_key=YANDEX_KEY,
            base_url=YANDEX_BASE_URL,
            project=YANDEX_FOLDER,
        )
        semaphore  = asyncio.Semaphore(concurrency)
        file_lock  = asyncio.Lock()
        pbar       = tqdm(total=len(pending), desc=f"Judge [{mode}]")

        async def process_and_save(sample: dict) -> dict:
            result = await process_fn(client, semaphore, sample)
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
                continue
            done[str(r["id"])] = r

    all_results = list(done.values())
    valid = [r for r in all_results if r["label_pred"] != -1]

    if len(all_results) > len(valid):
        print(f"\n⚠️  Ошибок (label_pred=-1): {len(all_results) - len(valid)}")

    y_true = [r["label_true"] for r in valid]
    y_pred = [r["label_pred"] for r in valid]

    print(f"\nРезультаты: {output_path}")
    print_metrics(y_true, y_pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Judge (Yandex Cloud)")
    parser.add_argument(
        "--mode",
        choices=["single", "multi"],
        default="single",
        help="single (default): 1 API-вызов/сэмпл; multi: 4 субагента + главный (5 вызовов)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Выходной JSONL файл (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=MAX_CONCURRENT,
        help=f"Макс. параллельных API-вызовов (default: {MAX_CONCURRENT})",
    )
    args = parser.parse_args()
    asyncio.run(main(output_path=args.output, concurrency=args.concurrency, mode=args.mode))
