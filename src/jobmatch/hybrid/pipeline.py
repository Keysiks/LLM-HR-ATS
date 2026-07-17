"""
Гибридный пайплайн: Embedder (MLP) + LLM Judge fallback.

Порядок обработки каждой пары (resume, job):
  1. Поиск предобученных эмбеддингов по хэшам текстов.
  2. MLP-классификатор выдаёт вероятности; если уверен (prob >= threshold)
     И предсказывает крайний класс {No Fit, Good Fit} — возвращает результат.
  3. Иначе — LLM Judge c промптом idea2-fewshot.

Примечание по HyRe:
  HyRe-аугментация вакансий уже реализована в baselines/hyre/hyre.py.
  Текущие эмбеддинги в embeddings/*.npy вычислены БЕЗ HyRe-аугментации.
  Когда Олег пересчитает эмбеддинги с аугментированными вакансиями —
  путь к ним можно передать через параметр embeddings_dir.

Запуск через main_test.py:
  run_hybrid_eval()
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from jobmatch import config

logger = logging.getLogger(__name__)

LABEL_MAP_INT = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}

# Индексы классов для MLP
CLASS_NO_FIT = 0
CLASS_GOOD_FIT = 2

EMBEDDINGS_DIR = Path(__file__).parents[2] / "embeddings"

AVAILABLE_MODELS: list[str] = [
    "rubert-tiny2",
    "rubert-base",
    "multilingual-e5-large",
    "bge-m3",
    "rubert-tiny2-confit",
    "multilingual-e5-base-confit",
    "bge-m3-confit",
    # HyRe-аугментированные варианты (после generate_hyre_embeddings.py):
    "bge-m3-hyre",
    "bge-m3-confit-hyre",
    "multilingual-e5-large-hyre",
    "multilingual-e5-base-confit-hyre",
    "rubert-tiny2-confit-hyre",
]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _build_features(res: np.ndarray, vac: np.ndarray) -> np.ndarray:
    """Construct feature vector: [resume, vacancy, |resume-vacancy|, resume*vacancy]."""
    return np.hstack([res, vac, np.abs(res - vac), res * vac])


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _load_val_ids(data_dir: Path) -> set[str]:
    """Загружает ID валидационных сэмплов, если файл существует."""
    val_ids_path = data_dir / "train_500_stratified_ids.csv"
    if val_ids_path.exists():
        val_ids = set(pd.read_csv(val_ids_path)["id"].astype(str))
        logger.info("Val IDs loaded: %d (excluded from MLP training)", len(val_ids))
        return val_ids
    return set()


# ---------------------------------------------------------------------------
# HybridPipeline
# ---------------------------------------------------------------------------

class HybridPipeline:
    """
    MLP на предобученных эмбеддингах + LLM Judge (idea2-fewshot) как fallback.

    Args:
        model_name:      Имя модели эмбеддингов (из AVAILABLE_MODELS).
        threshold:       Минимальная уверенность MLP для прохождения без LLM.
        anti_threshold:  Макс вероятность противоположного крайнего класса для прохождения.
        embeddings_dir:  Папка с npy-файлами (по умолчанию ./embeddings/).
        exclude_val:     Исключать ли валидационные сэмплы из обучения MLP (по умолчанию True).
    """

    def __init__(
        self,
        model_name: str = "bge-m3-confit",
        threshold: float = 0.8,
        anti_threshold: float = 0.10,
        embeddings_dir: Path = EMBEDDINGS_DIR,
        exclude_val: bool = True,
        use_hyre: bool = False,
    ) -> None:
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(f"Unknown model: {model_name}. Available: {AVAILABLE_MODELS}")

        self.model_name = model_name
        self.threshold = threshold
        self.anti_threshold = anti_threshold
        self.use_hyre = use_hyre

        # Загружаем HyRe-индекс если нужен (для predict() на текстах)
        self._hyre_index: dict[str, str] = {}
        if use_hyre:
            from jobmatch.hyre.generate import HYRE_OUTPUT, load_hyre_index
            self._hyre_index = load_hyre_index(HYRE_OUTPUT)
            logger.info("HyRe index loaded: %d jobs augmented", len(self._hyre_index))

        logger.info("Loading embeddings: %s (exclude_val=%s, hyre=%s)", model_name, exclude_val, use_hyre)
        self._emb_index, self._mlp = self._build_mlp(
            embeddings_dir, model_name, exclude_val, use_hyre, self._hyre_index
        )

        logger.info("Building LLM chain (idea2-fewshot)...")
        self._llm_chain = self._build_llm_chain()

        self.n_mlp = 0
        self.n_llm = 0
        self.n_miss = 0

    # ------------------------------------------------------------------
    # Build helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_mlp(
        embeddings_dir: Path, model_name: str, exclude_val: bool = True,
        use_hyre: bool = False, hyre_index: dict[str, str] | None = None,
    ) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], make_pipeline]:
        """Загружает эмбеддинги, строит lookup-индекс, обучает MLP."""
        _train_norm = config.DATA_DIR / "train_norm.csv"
        train_df = pd.read_csv(_train_norm if _train_norm.exists() else config.DATA_DIR / "train.csv")

        res_train = np.load(embeddings_dir / f"{model_name}_train_resume.npy")
        vac_train = np.load(embeddings_dir / f"{model_name}_train_vacancy.npy")

        if len(train_df) != len(res_train):
            raise ValueError(
                f"train.csv rows ({len(train_df)}) != embeddings rows ({len(res_train)})"
            )

        # Исключаем val-сэмплы из обучения MLP если exclude_val=True
        val_ids = _load_val_ids(config.DATA_DIR) if exclude_val else set()
        fit_mask = ~train_df["id"].astype(str).isin(val_ids)
        logger.info(
            "MLP train split: %d / %d (excluded %d val samples)",
            fit_mask.sum(), len(train_df), (~fit_mask).sum(),
        )

        # Загружаем функцию аугментации один раз если нужна
        get_augmented_job = None
        if use_hyre and hyre_index:
            from jobmatch.hyre.generate import get_augmented_job

        # Строим индекс по ВСЕМ парам (val тоже нужен для lookup при predict)
        # Ключ — (md5(resume), md5(job_или_augmented_job))
        emb_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for i, row in train_df.iterrows():
            job_text = row["job_description_text"]
            if get_augmented_job:
                job_text = get_augmented_job(job_text, hyre_index)
            key = (_md5(str(row["resume_text"])), _md5(job_text))
            emb_index[key] = (res_train[i], vac_train[i])

        logger.info("Embedding index built: %d unique pairs", len(emb_index))

        # Обучаем MLP только на fit_mask строках
        y_train = (
            train_df["label"].map(LABEL_MAP_INT).fillna(0).astype(int).values
        )
        X_train = _build_features(res_train, vac_train)
        X_train, y_train = X_train[fit_mask], y_train[fit_mask]

        mlp = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                max_iter=500,
                random_state=42,
            ),
        )
        sample_weights = compute_sample_weight("balanced", y_train)
        mlp.fit(X_train, y_train, mlpclassifier__sample_weight=sample_weights)
        logger.info("MLP trained on %d samples (balanced weights)", len(y_train))

        return emb_index, mlp

    @staticmethod
    def _build_llm_chain():
        """Синхронная цепочка: prompt idea2-fewshot -> LLM -> JudgeResponse."""
        from langchain_openai import ChatOpenAI

        from jobmatch.schemas import JudgeResponse
        from jobmatch.prompts.registry import get_prompt

        llm = ChatOpenAI(
            model=config.MODEL_NAME,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            temperature=0,
        )
        return get_prompt("idea2-fewshot") | llm.with_structured_output(JudgeResponse)

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _get_opposite_class_prob(self, probs: np.ndarray, pred: int) -> float:
        """Get probability of opposite extreme class."""
        return float(probs[CLASS_GOOD_FIT] if pred == CLASS_NO_FIT else probs[CLASS_NO_FIT])

    def _should_use_mlp(self, probs: np.ndarray, pred: int) -> bool:
        """Check if MLP confidence and opposite class probability meet thresholds."""
        if pred not in (CLASS_NO_FIT, CLASS_GOOD_FIT):
            return False

        if float(probs[pred]) < self.threshold:
            return False

        return self._get_opposite_class_prob(probs, pred) < self.anti_threshold

    def _augment_job_if_needed(self, job: str) -> str:
        """Apply HyRe augmentation if enabled."""
        if self.use_hyre and self._hyre_index:
            from jobmatch.hyre.generate import get_augmented_job
            return get_augmented_job(job, self._hyre_index)
        return job

    def predict(self, resume: str, job: str) -> tuple[int, str]:
        """
        Основная функция предсказания: MLP если уверен, иначе LLM.

        Returns:
            (label_int, summary_str) — совместимо с predict_fn evaluator'а.
        """
        # Применяем HyRe-аугментацию если включена (как при построении индекса)
        job_key = self._augment_job_if_needed(job)

        key = (_md5(resume), _md5(job_key))
        pair = self._emb_index.get(key)

        if pair is not None:
            res_emb, vac_emb = pair
            X = _build_features(res_emb.reshape(1, -1), vac_emb.reshape(1, -1))
            probs = self._mlp.predict_proba(X)[0]
            pred = int(np.argmax(probs))
            conf = float(probs[pred])

            if self._should_use_mlp(probs, pred):
                opposite = self._get_opposite_class_prob(probs, pred)
                self.n_mlp += 1
                return pred, f"[Embedder/{self.model_name}] conf={conf:.2f} opp={opposite:.2f}"
        else:
            self.n_miss += 1
            logger.debug("No embedding found for pair, going to LLM directly")

        # LLM fallback
        self.n_llm += 1
        try:
            response = self._llm_chain.invoke(
                {"resume": resume, "job_description": job}
            )
            label = config.LABEL_MAP[response.label]
            return label, f"[LLM] {response.summary}"
        except Exception as exc:
            logger.error("LLM fallback error: %s", exc)
            return 0, f"[ERROR] {exc}"

    def _get_total_predictions(self) -> int:
        """Возвращает общее количество предсказаний (MLP + LLM)."""
        return self.n_mlp + self.n_llm

    def _get_mlp_percentage(self, total: int | None = None) -> float:
        """Вычисляет процент предсказаний через MLP."""
        total = total or self._get_total_predictions()
        return 100 * self.n_mlp / total if total > 0 else 0.0

    def log_stats(self) -> None:
        total = self._get_total_predictions()
        if total == 0:
            return
        mlp_pct = self._get_mlp_percentage(total)
        logger.info(
            "Routing stats — total: %d | MLP: %d (%.1f%%) | LLM: %d (%.1f%%) | miss: %d",
            total,
            self.n_mlp, mlp_pct,
            self.n_llm, 100 - mlp_pct,
            self.n_miss,
        )


# ---------------------------------------------------------------------------
# Точка входа для main_test.py
# ---------------------------------------------------------------------------

def run_hybrid_eval(
    model_name: str = "multilingual-e5-large",
    threshold: float = 0.8,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    dataset_name: str | None = None,
) -> None:
    """
    Запускает гибридный пайплайн через Langfuse evaluator.

    model_name и threshold можно переопределить через env:
        EMB_MODEL=bge-m3 EMB_THRESHOLD=0.75 python main_test.py
    """
    import os

    from jobmatch.evaluation.dataset import LANGFUSE_TRAIN_DATASET
    from jobmatch.evaluation.evaluator import run_eval

    model_name = os.getenv("EMB_MODEL", model_name)
    threshold = float(os.getenv("EMB_THRESHOLD", str(threshold)))

    logger.info(
        "Starting hybrid eval: model=%s, threshold=%.2f, LLM=%s",
        model_name, threshold, config.MODEL_NAME,
    )

    pipeline = HybridPipeline(
        model_name=model_name,
        threshold=threshold,
        embeddings_dir=embeddings_dir,
    )

    run_eval(
        predict_fn=pipeline.predict,
        run_name=config.RUN_NAME,
        model_name=f"{model_name}+{config.MODEL_NAME}",
        dataset_name=dataset_name or LANGFUSE_TRAIN_DATASET,
    )

    pipeline.log_stats()
    total = pipeline._get_total_predictions()
    if total > 0:
        mlp_pct = pipeline._get_mlp_percentage(total)
        print(
            f"\nRouting: MLP={pipeline.n_mlp} ({mlp_pct:.1f}%), "
            f"LLM={pipeline.n_llm}, miss={pipeline.n_miss}"
        )
    else:
        print("\nNo predictions made.")
