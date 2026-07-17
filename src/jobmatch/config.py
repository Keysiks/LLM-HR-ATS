"""Конфигурация: переменные окружения, пути, константы.

Значения читаются из .env в корне репозитория (см. .env.example).
Ключи проверяются лениво — модуль импортируется без секретов,
ошибка возникает только при реальной попытке сходить в API.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR: Path = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")

# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------

DATA_DIR: Path = ROOT_DIR / "data"
RESULTS_DIR: Path = ROOT_DIR / "results"
LOGS_DIR: Path = ROOT_DIR / "logs"
EMBEDDINGS_DIR: Path = ROOT_DIR / "embeddings"

# ---------------------------------------------------------------------------
# LLM-провайдеры
# ---------------------------------------------------------------------------

OPENAI_API_KEY: str | None = os.getenv("OpenAI_Token")
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://hydragpt.ru/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "kimi-k2p6")

OPENROUTER_KEY: str | None = os.getenv("OPENROUTER_KEY")
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

GIGACHAT_CREDENTIALS: str | None = os.getenv("GIGACHAT_AUTHORIZAION_KEY")
GIGACHAT_MODEL_NAME: str = os.getenv("GIGACHAT_MODEL_NAME", "GigaChat-Pro")

YANDEX_KEY: str | None = os.getenv("YANDEX_KEY")
YANDEX_FOLDER_ID: str | None = os.getenv("YANDEX_FOLDER_ID")

# ---------------------------------------------------------------------------
# Langfuse — трейсинг отключается автоматически, если ключи не заданы
# ---------------------------------------------------------------------------

LANGFUSE_PUBLIC_KEY: str | None = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY: str | None = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
LANGFUSE_ENABLED: bool = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)

# ---------------------------------------------------------------------------
# Прогон
# ---------------------------------------------------------------------------

MAX_CONCURRENT: int = int(os.getenv("MAX_CONCURRENT", "50"))
RUN_NAME: str = os.getenv("RUN_NAME", "judge-run")

LABEL_MAP: dict[str, int] = {
    "Good Fit": 2,
    "Potential Fit": 1,
    "No Fit": 0,
}
INT_TO_LABEL: dict[int, str] = {v: k for k, v in LABEL_MAP.items()}


def require(name: str) -> str:
    """Возвращает значение обязательной переменной окружения.

    Вызывать в момент обращения к API, а не на импорте: репозиторий
    должен импортироваться и без настроенного .env.
    """
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Переменная окружения {name} не задана. "
            f"Скопируйте .env.example в .env и заполните ключи."
        )
    return value


class lazy:
    """Отложенное создание клиента.

    SDK-клиенты падают при инициализации без API-ключа, поэтому создавать их
    на уровне модуля нельзя — иначе пакет не импортируется без .env.
    Прокси создаёт объект при первом обращении к атрибуту:

        client = config.lazy(lambda: OpenAI(api_key=config.require("OpenAI_Token")))
        client.chat.completions.create(...)   # вот здесь и создаётся
    """

    __slots__ = ("_factory", "_obj")

    def __init__(self, factory):
        object.__setattr__(self, "_factory", factory)
        object.__setattr__(self, "_obj", None)

    def _resolve(self):
        obj = object.__getattribute__(self, "_obj")
        if obj is None:
            obj = object.__getattribute__(self, "_factory")()
            object.__setattr__(self, "_obj", obj)
        return obj

    def __getattr__(self, name):
        return getattr(self._resolve(), name)
