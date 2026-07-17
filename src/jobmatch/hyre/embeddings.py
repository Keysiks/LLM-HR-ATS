"""
Генерирует base и/или HyRe-аугментированные эмбеддинги для всех моделей.

Поддерживает:
- HuggingFace модели (скачиваются автоматически)
- Локальные finetuned модели из папки finetuned_models/

После запуска в embeddings/ появятся:
  {model}_train_resume.npy      — encode(resume)          [base]
  {model}_train_vacancy.npy     — encode(job)              [base]
  {model}-hyre_train_vacancy.npy — encode(job + hyp_resume) [HyRe]
  {model}-hyre_train_resume.npy  — symlink на base resume    [HyRe]
  (аналогично для test)

Запуск:
  # Только HyRe-вакансии для bge-m3-confit (локальная модель):
  python -m jobmatch.hyre.embeddings --model bge-m3-confit --mode hyre

  # Base эмбеддинги для bge-m3-confit (если ещё не считал):
  python -m jobmatch.hyre.embeddings --model bge-m3-confit --mode base

  # Всё сразу:
  python -m jobmatch.hyre.embeddings --model bge-m3-confit --mode all

  # Все модели, только HyRe:
  python -m jobmatch.hyre.embeddings --mode hyre
"""

from __future__ import annotations

import argparse
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from jobmatch.hyre.generate import HYRE_OUTPUT, get_augmented_job, load_hyre_index
from jobmatch import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EMBEDDINGS_DIR = Path("embeddings")
FINETUNED_DIR = Path("finetuned_models")
BATCH_SIZE = 32
SPLITS = ("train", "test")


# ---------------------------------------------------------------------------
# Model configs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    path: str           # HuggingFace ID или локальный путь
    resume_prefix: str = ""
    vacancy_prefix: str = ""


MODELS: dict[str, ModelConfig] = {
    "bge-m3": ModelConfig(path="BAAI/bge-m3"),
    "bge-m3-confit": ModelConfig(path=str(FINETUNED_DIR / "bge-m3-confit")),
    "multilingual-e5-large": ModelConfig(
        path="intfloat/multilingual-e5-large",
        resume_prefix="passage: ",
        vacancy_prefix="query: ",
    ),
    "multilingual-e5-base-confit": ModelConfig(
        path=str(FINETUNED_DIR / "multilingual-e5-base-confit"),
        resume_prefix="passage: ",
        vacancy_prefix="query: ",
    ),
    "rubert-tiny2": ModelConfig(path="cointegrated/rubert-tiny2"),
    "rubert-tiny2-confit": ModelConfig(path=str(FINETUNED_DIR / "rubert-tiny2-confit")),
    "rubert-base": ModelConfig(path="DeepPavlov/rubert-base-cased-sentence"),
}


# ---------------------------------------------------------------------------
# Embedding utils
# ---------------------------------------------------------------------------

def _load_model(cfg: ModelConfig) -> SentenceTransformer:
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info("Loading model: %s  (device=%s)", cfg.path, device)
    return SentenceTransformer(cfg.path, device=device)


def _encode(model: SentenceTransformer, texts: list[str], prefix: str = "") -> np.ndarray:
    if prefix:
        texts = [prefix + t for t in texts]
    return model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def _load_split(split: str) -> tuple[list[str], list[str]]:
    norm_path = config.DATA_DIR / f"{split}_norm.csv"
    orig_path = config.DATA_DIR / f"{split}.csv"
    path = norm_path if norm_path.exists() else orig_path
    logger.info("Loading %s", path.name)
    df = pd.read_csv(path)
    return df["resume_text"].fillna("").tolist(), df["job_description_text"].fillna("").tolist()


def _save_embeddings(path: Path, embeddings: np.ndarray) -> None:
    np.save(path, embeddings)
    logger.info("Saved %s", path)


def _get_embedding_path(model_name: str, split: str, file_type: str, is_hyre: bool = False) -> Path:
    """Returns path to embedding file. file_type: 'resume' or 'vacancy'."""
    prefix = f"{model_name}-hyre" if is_hyre else model_name
    return EMBEDDINGS_DIR / f"{prefix}_{split}_{file_type}.npy"


# ---------------------------------------------------------------------------
# Generate base embeddings
# ---------------------------------------------------------------------------

def generate_base(model_name: str, cfg: ModelConfig) -> None:
    """Генерирует сырые (без HyRe) эмбеддинги резюме и вакансий."""
    EMBEDDINGS_DIR.mkdir(exist_ok=True)
    model = _load_model(cfg)

    for split in SPLITS:
        res_path = _get_embedding_path(model_name, split, "resume")
        vac_path = _get_embedding_path(model_name, split, "vacancy")

        if res_path.exists() and vac_path.exists():
            logger.info("Base embeddings already exist for %s/%s, skipping", model_name, split)
            continue

        resumes, jobs = _load_split(split)

        if not res_path.exists():
            logger.info("Encoding %s/%s resume: %d samples", model_name, split, len(resumes))
            emb = _encode(model, resumes, cfg.resume_prefix)
            _save_embeddings(res_path, emb)

        if not vac_path.exists():
            logger.info("Encoding %s/%s vacancy: %d samples", model_name, split, len(jobs))
            emb = _encode(model, jobs, cfg.vacancy_prefix)
            _save_embeddings(vac_path, emb)


# ---------------------------------------------------------------------------
# Generate HyRe embeddings
# ---------------------------------------------------------------------------

def generate_hyre(model_name: str, cfg: ModelConfig) -> None:
    """
    Генерирует HyRe-аугментированные vacancy эмбеддинги.
    Resume эмбеддинги — копируются/генерируются из base.
    """
    if not HYRE_OUTPUT.exists():
        raise FileNotFoundError(
            f"HyRe output not found: {HYRE_OUTPUT}\n"
            "Сначала запусти: python -m jobmatch.hyre.generate  (или run_hyre_all_train)"
        )

    hyre_index = load_hyre_index(HYRE_OUTPUT)
    if not hyre_index:
        raise RuntimeError("HyRe index пустой — сначала запусти генерацию гипотетических резюме")

    logger.info("HyRe index loaded: %d unique jobs augmented", len(hyre_index))

    EMBEDDINGS_DIR.mkdir(exist_ok=True)
    model = _load_model(cfg)

    for split in SPLITS:
        vac_path = _get_embedding_path(model_name, split, "vacancy", is_hyre=True)
        res_path = _get_embedding_path(model_name, split, "resume", is_hyre=True)
        base_res_path = _get_embedding_path(model_name, split, "resume", is_hyre=False)

        if not vac_path.exists():
            _, jobs = _load_split(split)
            augmented_jobs = [get_augmented_job(j, hyre_index) for j in jobs]
            n_aug = sum(1 for j, aj in zip(jobs, augmented_jobs) if j != aj)
            logger.info(
                "%s/%s: %d/%d jobs augmented with HyRe (%.1f%%)",
                model_name, split, n_aug, len(jobs), 100 * n_aug / max(len(jobs), 1),
            )
            emb = _encode(model, augmented_jobs, cfg.vacancy_prefix)
            _save_embeddings(vac_path, emb)
        else:
            logger.info("HyRe vacancy embeddings already exist for %s/%s, skipping", model_name, split)

        if res_path.exists():
            logger.info("HyRe resume embeddings already exist for %s/%s, skipping", model_name, split)
        elif base_res_path.exists():
            shutil.copy2(base_res_path, res_path)
            logger.info("Copied resume embeddings: %s -> %s", base_res_path.name, res_path.name)
        else:
            logger.info("Base resume embeddings not found, generating for %s/%s...", model_name, split)
            resumes, _ = _load_split(split)
            emb = _encode(model, resumes, cfg.resume_prefix)
            _save_embeddings(res_path, emb)
            _save_embeddings(base_res_path, emb)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate base/HyRe embeddings")
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()) + ["all"],
        default="bge-m3-confit",
        help="Model to use. 'all' = все модели из MODELS.",
    )
    parser.add_argument(
        "--mode",
        choices=["base", "hyre", "all"],
        default="hyre",
        help="base = только сырые, hyre = только HyRe-вакансии, all = оба",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    models_to_run: dict[str, ModelConfig] = (
        MODELS if args.model == "all" else {args.model: MODELS[args.model]}
    )

    for name, cfg in models_to_run.items():
        logger.info("\n=== Model: %s ===", name)
        try:
            if args.mode in ("base", "all"):
                generate_base(name, cfg)
            if args.mode in ("hyre", "all"):
                generate_hyre(name, cfg)
        except Exception as exc:
            logger.error("Failed for %s: %s", name, exc)
            raise

    logger.info("\nDone. Available HyRe models:")
    for f in sorted(EMBEDDINGS_DIR.glob("*-hyre_train_vacancy.npy")):
        model = f.name.replace("_train_vacancy.npy", "")
        logger.info("  %s", model)


if __name__ == "__main__":
    main()
