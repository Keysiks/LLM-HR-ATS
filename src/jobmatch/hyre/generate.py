"""
HyRe — Hypothetical Resume Embedding
Адаптация метода из статьи ConFit v2 (arXiv:2502.12361).

Для каждой уникальной вакансии генерирует «идеальное» гипотетическое резюме.
Результат используется энкодером: эмбеддинг вакансии = encode(job + hypothetical_resume).

Запуск:
    python -m jobmatch.hyre.generate --ids data/train_500_stratified_ids.csv
    python -m jobmatch.hyre.generate  # все вакансии из train.csv
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from tqdm.asyncio import tqdm

from jobmatch import config

logger = logging.getLogger(__name__)

HYRE_OUTPUT: Path = config.DATA_DIR / "hypothetical_resumes.jsonl"


def _job_hash(job_text: str) -> str:
    return hashlib.md5(job_text.encode()).hexdigest()


def _load_data_csv(split: str) -> pd.DataFrame:
    """Загружает норм-версию датасета если есть, иначе оригинал."""
    norm_path = config.DATA_DIR / f"{split}_norm.csv"
    orig_path = config.DATA_DIR / f"{split}.csv"
    path = norm_path if norm_path.exists() else orig_path
    logger.info("Loading %s", path.name)
    return pd.read_csv(path)




# ---------------------------------------------------------------------------
# Hardcoded few-shot примеры
# 3 домена: бухгалтерия / data engineering / business analysis.
# Написаны вручную — каждое резюме закрывает все требования вакансии,
# показывая модели ожидаемый уровень детализации и структуру.
# ---------------------------------------------------------------------------

_HYRE_FEW_SHOT: list[dict] = [
    {
        "job": (
            "Должность: Старший бухгалтер\n"
            "Локация: Atlanta, GA (Гибридный)\n\n"
            "Обязанности:\n"
            "Ведение главной книги: подготовка бухгалтерских проводок и отчётности.\n"
            "Ежемесячное закрытие: предоплаты, начисления, расчёт заработной платы, льготы.\n"
            "Межкомпанийские расчёты и сверка счетов баланса.\n\n"
            "Требования:\n"
            "5+ лет опыта в корпоративном бухгалтерском учёте.\n"
            "Знание GAAP, опыт закрытия месяца.\n"
            "Excel продвинутый уровень, ERP (SAP или Oracle)."
        ),
        "resume": (
            "Professional Summary\n"
            "Старший бухгалтер с 8-летним опытом ведения главной книги и полного цикла "
            "закрытия месяца в крупных корпорациях. Специализация на подготовке бухгалтерских "
            "проводок, сверке счетов и отчётности по GAAP.\n\n"
            "Навыки\n"
            "• Главная книга (General Ledger), закрытие месяца и квартала\n"
            "• Бухгалтерские проводки, начисления, предоплаты\n"
            "• Расчёт и учёт заработной платы (Payroll & Benefits)\n"
            "• Межкомпанийские транзакции и сверка счетов\n"
            "• GAAP, финансовая отчётность\n"
            "• SAP, Oracle, Microsoft Excel (продвинутый)\n\n"
            "Опыт\n"
            "Senior Accountant | Meridian Corp | 2018 – настоящее время\n"
            "• Ведение главной книги: 200+ бухгалтерских проводок ежемесячно\n"
            "• Полная ответственность за закрытие месяца в соответствии с графиком\n"
            "• Расчёт и ведение начислений по зарплате, льготам и арендному учёту\n"
            "• Сверка 40+ счетов баланса, устранение расхождений\n"
            "• Подготовка межкомпанийских расчётов и отчётности по связанным сторонам\n\n"
            "Staff Accountant | Alpha Industries | 2015 – 2018\n"
            "• Участие в ежемесячном закрытии: предоплаты, начисления\n"
            "• Сверка счетов AP/AR, поддержка внешних аудиторов\n\n"
            "Образование\n"
            "B.S. Accounting — Georgia State University, 2015"
        ),
    },
    {
        "job": (
            "Должность: Data Engineer | SaaS-компания в сфере AI и AdTech\n\n"
            "Требования:\n"
            "Не менее 8 лет профессионального инженерного опыта.\n"
            "Не менее 5 лет практического опыта в data engineering со Scala/Spark.\n"
            "Не менее 3 лет разработки REST API на Java и Spring.\n"
            "Опыт проектирования ETL/ELT-пайплайнов и облачных платформ (AWS/GCP/Azure).\n"
            "Знание SQL, опыт работы с Kafka."
        ),
        "resume": (
            "Professional Summary\n"
            "Data Engineer с 9-летним опытом проектирования масштабируемых data-платформ "
            "для SaaS-продуктов. Специализация: Scala/Spark для batch-обработки и "
            "Java Spring для REST API-интеграций.\n\n"
            "Навыки\n"
            "• Scala, Apache Spark (6 лет)\n"
            "• Java, Spring Boot, REST API (4 года)\n"
            "• Python, SQL (продвинутый)\n"
            "• AWS: S3, EMR, Glue, Lambda, Redshift\n"
            "• Apache Kafka, Apache Airflow\n"
            "• ETL/ELT-пайплайны, data modeling\n\n"
            "Опыт\n"
            "Senior Data Engineer | AdStream Inc. (AI/AdTech SaaS) | 2019 – настоящее время\n"
            "• Проектирование ETL-пайплайнов на Scala/Spark: обработка 5 ТБ данных в сутки\n"
            "• Разработка REST API на Java Spring для интеграции с DSP/SSP партнёрами\n"
            "• Миграция legacy ETL на облачную архитектуру AWS (EMR, Glue, S3)\n"
            "• Оптимизация Redshift-запросов: сокращение времени выполнения на 40%\n\n"
            "Data Engineer | DataCorp | 2016 – 2019\n"
            "• Разработка Spark-джобов на Scala для агрегации и трансформации данных\n"
            "• Kafka-пайплайны для real-time обработки событий\n\n"
            "Software Engineer | StartupX | 2015 – 2016\n"
            "• Backend-разработка на Java Spring\n\n"
            "Образование\n"
            "M.S. Computer Science — Georgia Tech, 2015"
        ),
    },
    {
        "job": (
            "Должность: Business Analyst\n"
            "Локация: Lansing, MI | Длительность: 1+ год\n\n"
            "Требования:\n"
            "Минимум 12 лет общего опыта в роли BA.\n"
            "Минимум 7 лет проведения обзора бизнес-процессов и документирования требований.\n"
            "Минимум 5 лет проведения совещаний с руководителями по сложным вопросам.\n"
            "Минимум 5 лет предоставления стратегических рекомендаций.\n"
            "Опыт в государственном секторе приветствуется. Владение: Visio, JIRA, SQL."
        ),
        "resume": (
            "Professional Summary\n"
            "Старший Business Analyst с 13-летним опытом анализа бизнес-процессов, "
            "документирования требований и внедрения IT-решений в государственном секторе.\n\n"
            "Навыки\n"
            "• Анализ и оптимизация бизнес-процессов (BPR)\n"
            "• Выявление и документирование требований (BRD, FRS)\n"
            "• Проведение совещаний с C-level стейкхолдерами\n"
            "• Стратегические рекомендации и дорожные карты\n"
            "• Agile (Scrum), Waterfall\n"
            "• Visio, JIRA, Confluence, SQL, Excel\n\n"
            "Опыт\n"
            "Senior Business Analyst | Michigan Dept. of Technology | 2011 – настоящее время\n"
            "• 13 лет опыта BA на крупных государственных IT-проектах\n"
            "• Проведение обзоров бизнес-процессов: документирование требований для 25+ проектов\n"
            "• Модерация совещаний с директорами и межведомственными рабочими группами\n"
            "• Разработка стратегических рекомендаций для оптимизации процессов штата\n\n"
            "Business Analyst | Government IT Contractor | 2007 – 2011\n"
            "• Документирование AS-IS и TO-BE процессов, разработка технических заданий\n"
            "• Координация между бизнес-заказчиками и командами разработки\n\n"
            "Образование\n"
            "B.S. Information Systems — Michigan State University, 2007"
        ),
    },
]


def build_hyre_prompt() -> ChatPromptTemplate:
    """
    Few-shot ChatPromptTemplate для генерации гипотетического идеального резюме.

    Структура: system → 3× (human=вакансия, ai=идеальное резюме) → human=target.
    Примеры захардкожены: бухгалтерия / data engineering / business analysis.
    """
    messages: list[tuple[str, str]] = [
        (
            "system",
            "Ты — HR-специалист. По описанию вакансии составь идеальное резюме кандидата.\n\n"
            "ПРАВИЛА:\n"
            "1. Закрой ВСЕ ключевые требования вакансии: специализацию, навыки, инструменты, уровень опыта.\n"
            "2. Структура: Professional Summary → Навыки → Опыт (2-3 должности) → Образование.\n"
            "3. В Опыте — конкретные достижения, доказывающие соответствие требованиям.\n"
            "4. Лет опыта точно соответствует вакансии: если требуют 5+ лет — пиши 6-7 лет.\n"
            "5. Возвращай только текст резюме без пояснений и вводных фраз.",
        )
    ]

    for ex in _HYRE_FEW_SHOT:
        messages.append((
            "human",
            f"[Вакансия]\n{ex['job']}\n[Конец вакансии]\n\n"
            "Составь идеальное резюме кандидата для этой вакансии.",
        ))
        messages.append(("ai", ex["resume"]))

    messages.append((
        "human",
        "[Вакансия]\n{job_description}\n[Конец вакансии]\n\n"
        "Составь идеальное резюме кандидата для этой вакансии.",
    ))

    return ChatPromptTemplate.from_messages(messages)


_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def build_hyre_chain():
    """
    Строит цепочку для генерации резюме: prompt -> LLM -> str.
    Использует OpenRouter (OPENROUTER_KEY) с моделью HYRE_MODEL.
    Fallback на основной config если OPENROUTER_KEY не задан.
    """
    openrouter_key = os.getenv("OPENROUTER_KEY")
    hyre_model = os.getenv("HYRE_MODEL", "qwen/qwen3-5b")

    if openrouter_key:
        llm = ChatOpenAI(
            model=hyre_model,
            api_key=openrouter_key,
            base_url=_OPENROUTER_BASE_URL,
            temperature=0.3,
        )
        logger.info("HyRe LLM: %s via OpenRouter", hyre_model)
    else:
        llm = ChatOpenAI(
            model=config.MODEL_NAME,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            temperature=0.3,
        )
        logger.info("HyRe LLM: %s via Hydra (OPENROUTER_KEY not set)", config.MODEL_NAME)

    return build_hyre_prompt() | llm | StrOutputParser()


async def _generate_one(
    chain,
    job_hash: str,
    job_description: str,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Генерирует гипотетическое резюме для одной вакансии с ограничением параллелизма."""
    async with semaphore:
        result = {
            "job_hash": job_hash,
            "job_description_text": job_description,
            "hypothetical_resume": "",
        }
        try:
            result["hypothetical_resume"] = await chain.ainvoke({"job_description": job_description})
        except Exception as exc:
            logger.error("Error job_hash=%s: %s", job_hash, exc)
            result["error"] = str(exc)

        return result


async def run_hyre(
    job_descriptions: list[str],
    output_path: Path = HYRE_OUTPUT,
) -> list[dict]:
    """
    Генерирует гипотетические резюме для списка вакансий.

    - Дедуплицирует по MD5-хэшу текста вакансии.
    - Пропускает уже обработанные (resume-friendly).
    - Дозаписывает результаты в output_path (JSONL).

    Returns:
        Список новых результатов {job_hash, job_description_text, hypothetical_resume}.
    """
    # Дедупликация
    unique_jobs: dict[str, str] = {_job_hash(jd): jd for jd in job_descriptions}

    # Загружаем уже готовые
    done = _load_processed_hashes(output_path)

    pending = {h: jd for h, jd in unique_jobs.items() if h not in done}
    logger.info(
        "Unique jobs: %d | done: %d | pending: %d",
        len(unique_jobs), len(done), len(pending),
    )

    if not pending:
        logger.info("All jobs already processed.")
        return []

    chain = build_hyre_chain()
    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT)
    file_lock = asyncio.Lock()

    async def _process_and_save(job_hash: str, job_description: str) -> dict:
        result = await _generate_one(chain, job_hash, job_description, semaphore)
        async with file_lock:
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    tasks = [_process_and_save(h, jd) for h, jd in pending.items()]
    return await tqdm.gather(*tasks, desc="HyRe Generation")


def _load_jsonl_items(output_path: Path) -> list[dict]:
    """Загружает все элементы из JSONL файла, игнорируя ошибки парсинга."""
    if not output_path.exists():
        return []
    items = []
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return items


def _load_processed_hashes(output_path: Path) -> set[str]:
    """Загружает хэши уже обработанных вакансий из JSONL."""
    return {item["job_hash"] for item in _load_jsonl_items(output_path) if "job_hash" in item}


# ---------------------------------------------------------------------------
# Утилиты для использования результатов
# ---------------------------------------------------------------------------

def load_hyre_index(output_path: Path = HYRE_OUTPUT) -> dict[str, str]:
    """Загружает результаты HyRe из JSONL в виде job_hash -> hypothetical_resume."""
    return {
        item["job_hash"]: item["hypothetical_resume"]
        for item in _load_jsonl_items(output_path)
        if item.get("hypothetical_resume")
    }


def get_augmented_job(job_description: str, index: dict[str, str]) -> str:
    """
    Возвращает конкатенацию вакансии и гипотетического резюме.
    Если резюме ещё не сгенерировано — возвращает исходный текст вакансии.

    Формат: [job_description]\n\n[An Example Resume]\n[hypothetical_resume]
    """
    h = _job_hash(job_description)
    hyp = index.get(h)
    if not hyp:
        return job_description
    return f"{job_description}\n\n[An Example Resume]\n{hyp}"


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _load_job_descriptions(ids_file: Path | None, include_test: bool = False) -> list[str]:
    train = _load_data_csv("train")

    if ids_file is not None:
        try:
            ids_df = pd.read_csv(ids_file)
            col = "id" if "id" in ids_df.columns else ids_df.columns[0]
            ids = set(ids_df[col].astype(str))
        except Exception:
            ids = set(ids_file.read_text().splitlines()) - {"id", ""}
        train = train[train["id"].isin(ids)]
        logger.info("Filtered to %d samples from %s", len(train), ids_file.name)

    jobs = train["job_description_text"].tolist()

    if include_test:
        test = _load_data_csv("test")
        jobs += test["job_description_text"].tolist()
        logger.info("Added %d test job descriptions", len(test))

    return jobs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Generate hypothetical resumes (HyRe)")
    parser.add_argument("--ids", type=Path, default=None, help="CSV с колонкой id для фильтрации")
    parser.add_argument("--output", type=Path, default=HYRE_OUTPUT, help="Выходной JSONL файл")
    parser.add_argument("--include-test", action="store_true", help="Включить вакансии из test.csv")
    args = parser.parse_args()

    jobs = _load_job_descriptions(args.ids, include_test=args.include_test)
    asyncio.run(run_hyre(jobs, args.output))
    logger.info("Done. Results saved to %s", args.output)
