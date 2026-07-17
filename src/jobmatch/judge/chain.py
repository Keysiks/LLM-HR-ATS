"""LangChain-пайплайн прямого судьи: резюме + вакансия -> Good Fit / Potential Fit / No Fit."""

import asyncio
import json
import logging
from pathlib import Path

import pandas as pd
from langchain_openai import ChatOpenAI
from tqdm.asyncio import tqdm

from jobmatch import config
from jobmatch.prompts.registry import get_prompt
from jobmatch.schemas import JudgeResponse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Langfuse
# ---------------------------------------------------------------------------

def _make_langfuse_handler(sample_id: str):
    """Возвращает CallbackHandler с trace_id=sample_id или None если Langfuse отключён."""
    if not config.LANGFUSE_ENABLED:
        return None
    try:
        from langfuse.langchain import CallbackHandler
        return CallbackHandler(
            public_key=config.LANGFUSE_PUBLIC_KEY,
            secret_key=config.LANGFUSE_SECRET_KEY,
            host=config.LANGFUSE_HOST,
            trace_id=sample_id,
            tags=["idea1", "direct-judge", config.MODEL_NAME],
        )
    except ImportError:
        logger.warning("langfuse not installed — tracing disabled")
        return None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_chain(provider: str = "openai", response_schema=JudgeResponse):
    """
    Собирает цепь prompt -> LLM -> структурированный вывод.

    Args:
        provider: "openai" или "gigachat"
        response_schema: Pydantic модель для структурированного вывода
    """
    if provider == "openai":
        llm = ChatOpenAI(
            model=config.MODEL_NAME,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            temperature=0,
        )
    elif provider == "gigachat":
        from langchain_gigachat import GigaChat

        llm = GigaChat(
            credentials=config.GIGACHAT_CREDENTIALS,
            model=config.GIGACHAT_MODEL_NAME,
            verify_ssl_certs=False,
            temperature=0,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return get_prompt("idea1-judge") | llm.with_structured_output(response_schema)


async def process_one(
    chain,
    sample: dict,
    semaphore: asyncio.Semaphore,
) -> dict:
    async with semaphore:
        handler = _make_langfuse_handler(sample["id"])
        callbacks = [handler] if handler else []

        try:
            response: JudgeResponse = await chain.ainvoke(
                {
                    "resume": sample["resume_text"],
                    "job_description": sample["job_description_text"],
                },
                config={"callbacks": callbacks},
            )
            return {
                "id": sample["id"],
                "label": config.LABEL_MAP[response.label],
                "summary": response.summary,
            }
        except Exception as exc:
            logger.error("Error on %s: %s", sample["id"], exc)
            return {
                "id": sample["id"],
                "label": -1,
                "summary": str(exc),
            }


async def run_pipeline(
    samples: list[dict],
    output_path: Path,
    provider: str = "openai",
) -> list[dict]:
    """
    Запускает асинхронный пайплайн по всем samples.
    Результаты дозаписываются в output_path (JSONL) по мере готовности.
    Уже обработанные ID пропускаются — resume-friendly.

    Args:
        samples: Список примеров для обработки
        output_path: Путь к выходному JSONL файлу
        provider: "openai" или "gigachat"
    """
    done_ids: set[str] = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    pending = [s for s in samples if s["id"] not in done_ids]
    logger.info("Total: %d, done: %d, pending: %d", len(samples), len(done_ids), len(pending))

    if not pending:
        logger.info("All samples already processed.")
        return []

    chain = build_chain(provider=provider)
    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT)
    file_lock = asyncio.Lock()

    async def process_and_save(sample: dict) -> dict:
        result = await process_one(chain, sample, semaphore)
        async with file_lock:
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    tasks = [process_and_save(s) for s in pending]
    results = await tqdm.gather(*tasks, desc="Idea1 Direct Judge")
    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_samples(ids_file: Path | None = None) -> list[dict]:
    """
    Загружает пары из train + test.
    ids_file — CSV с колонкой 'id' или plain-text (один ID на строку).
    """
    train = pd.read_csv(config.DATA_DIR / "train.csv")
    test = pd.read_csv(config.DATA_DIR / "test.csv")
    df = pd.concat([train, test], ignore_index=True)

    if ids_file is not None:
        ids_path = Path(ids_file)
        # Поддержка CSV с заголовком и plain-text без заголовка
        try:
            ids_df = pd.read_csv(ids_path)
            if "id" in ids_df.columns:
                ids = set(ids_df["id"].astype(str))
            else:
                ids = set(ids_df.iloc[:, 0].astype(str))
        except Exception:
            ids = set(ids_path.read_text().splitlines()) - {"id", ""}

        df = df[df["id"].isin(ids)]
        logger.info("Filtered to %d samples from %s", len(df), ids_path.name)

    return df[["id", "resume_text", "job_description_text", "label"]].to_dict("records")
