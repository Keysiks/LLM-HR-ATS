"""
Fine-tuning энкодера с HyRe-аугментацией и RUM hard negatives.

Отличия от finetune_embeddings.py (Олег):
  - Anchor = job + hypothetical_resume (HyRe-аугментация вакансии)
  - Negative = runner-up hard negative из runner_up_mining.py (вместо rejected-резюме)
  - Fallback: если RUM-файл не найден — используем классические No Fit как негативы

Запуск:
    python -m jobmatch.hyre.finetune
    python -m jobmatch.hyre.finetune --rum-file data/rum_bge-m3-confit.jsonl
"""

from __future__ import annotations

import gc
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.evaluation import TripletEvaluator
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments

from jobmatch.hyre.generate import HYRE_OUTPUT, get_augmented_job, load_hyre_index
from jobmatch import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SEED = 42
OUTPUT_DIR = Path("finetuned_models")

EFFECTIVE_BATCH_SIZE = 256
MINI_BATCH_SIZE = 4
EPOCHS = 3
WARMUP_RATIO = 0.1
VAL_SPLIT = 0.1

RESUME_COL = "resume_text"
JOB_COL = "job_description_text"
LABEL_MAP = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}


@dataclass(frozen=True)
class ModelConfig:
    path: str
    resume_prefix: str = ""
    vacancy_prefix: str = ""
    mini_batch_size: int = MINI_BATCH_SIZE
    model_kwargs: dict = field(default_factory=dict)


MODELS: dict[str, ModelConfig] = {
    "bge-m3-confit-hyre": ModelConfig(
        path="finetuned_models/bge-m3-confit",   # стартуем с уже дообученной модели
        model_kwargs={"trust_remote_code": True},
    ),
    # "bge-m3-hyre": ModelConfig(
    #     path="BAAI/bge-m3",
    #     model_kwargs={"trust_remote_code": True},
    # ),
    # "multilingual-e5-base-confit-hyre": ModelConfig(
    #     path="finetuned_models/multilingual-e5-base-confit",
    #     resume_prefix="passage: ",
    #     vacancy_prefix="query: ",
    # ),
}


# ---------------------------------------------------------------------------
# Reproducibility & Device
# ---------------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> str:
    """Выбирает доступное вычислительное устройство."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _load_train_df() -> pd.DataFrame:
    norm_path = config.DATA_DIR / "train_norm.csv"
    path = norm_path if norm_path.exists() else config.DATA_DIR / "train.csv"
    df = pd.read_csv(path)
    if not pd.api.types.is_numeric_dtype(df["label"]):
        df["label"] = df["label"].map(LABEL_MAP).fillna(0).astype(int)
    logger.info(
        "Loaded %d train rows from %s | label dist:\n%s",
        len(df), path.name, df["label"].value_counts().to_string(),
    )
    return df


def load_rum_index(rum_file: Path) -> dict[str, list[str]]:
    """Загружает RUM-негативы: job_text → list of hard negative resumes."""
    rum: dict[str, list[str]] = {}
    with open(rum_file, encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                rum.setdefault(item["job_text"], []).append(item["negative_resume"])
            except Exception:
                pass
    logger.info("RUM index loaded: %d unique jobs with hard negatives", len(rum))
    return rum


def _build_triplet(
    anchor: str,
    positive: str,
    negative: str,
    model_cfg: ModelConfig,
) -> dict:
    """Вспомогательная функция для построения одного триплета."""
    return {
        "anchor": anchor,
        "positive": model_cfg.resume_prefix + str(positive),
        "negative": model_cfg.resume_prefix + str(negative),
    }


def mine_triplets_hyre(
    df: pd.DataFrame,
    model_cfg: ModelConfig,
    hyre_index: dict[str, str],
    rum_index: dict[str, list[str]] | None,
) -> list[dict]:
    """
    Строит триплеты с HyRe-аугментацией якоря и RUM hard negatives.

    Anchor   = vacancy_prefix + (job + hypothetical_resume)  [HyRe]
    Positive = resume_prefix + good/potential fit resume
    Negative = resume_prefix + RUM hard negative
               fallback: No Fit резюме для той же вакансии
    """
    all_no_fits = df[df["label"] == 0][RESUME_COL].tolist()
    examples: list[dict] = []
    n_hyre_miss = 0
    n_rum_miss = 0

    for job, group in df.groupby(JOB_COL):
        # HyRe-аугментация вакансии
        aug_job = get_augmented_job(str(job), hyre_index)
        if aug_job == str(job):
            n_hyre_miss += 1

        anchor = model_cfg.vacancy_prefix + aug_job

        positives = group[group["label"].isin([1, 2])][RESUME_COL].tolist()
        no_fits_local = group[group["label"] == 0][RESUME_COL].tolist()

        # RUM-пул для этой вакансии
        rum_pool = rum_index.get(str(job)) if rum_index else None
        if not rum_pool:
            n_rum_miss += 1
            rum_pool = no_fits_local if no_fits_local else all_no_fits

        for pos_res in positives:
            neg_res = random.choice(rum_pool)
            examples.append(_build_triplet(anchor, pos_res, neg_res, model_cfg))

    logger.info(
        "Mined %d triplets | HyRe miss: %d | RUM miss (used fallback): %d",
        len(examples), n_hyre_miss, n_rum_miss,
    )
    return examples


def split_dataset(examples: list[dict]) -> tuple[Dataset, Dataset]:
    random.shuffle(examples)
    cut = int(len(examples) * (1 - VAL_SPLIT))
    train_ds = Dataset.from_list(examples[:cut])
    val_ds = Dataset.from_list(examples[cut:])
    logger.info("Train: %d | Val: %d", len(train_ds), len(val_ds))
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Fine-Tuning
# ---------------------------------------------------------------------------

def finetune_model(
    model_name: str,
    model_cfg: ModelConfig,
    hyre_index: dict[str, str],
    rum_index: dict[str, list[str]] | None,
) -> None:
    output_path = OUTPUT_DIR / model_name
    if output_path.exists():
        logger.info("[%s] Already at %s. Skipping.", model_name, output_path)
        return

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    logger.info("[%s] Loading %s on %s...", model_name, model_cfg.path, device)

    model_kwargs = {
        "torch_dtype": torch.bfloat16 if device != "mps" else torch.float32,
        **model_cfg.model_kwargs,
    }
    model = SentenceTransformer(model_cfg.path, device=device, model_kwargs=model_kwargs)
    model.max_seq_length = 4092

    df = _load_train_df()
    examples = mine_triplets_hyre(df, model_cfg, hyre_index, rum_index)
    train_ds, val_ds = split_dataset(examples)

    loss = CachedMultipleNegativesRankingLoss(
        model=model,
        mini_batch_size=model_cfg.mini_batch_size,
    )

    evaluator = TripletEvaluator(
        anchors=val_ds["anchor"],
        positives=val_ds["positive"],
        negatives=val_ds["negative"],
        name="val",
    )

    use_bf16 = device == "cuda"
    args = SentenceTransformerTrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=EFFECTIVE_BATCH_SIZE,
        per_device_eval_batch_size=EFFECTIVE_BATCH_SIZE,
        warmup_ratio=WARMUP_RATIO,
        learning_rate=2e-5,
        weight_decay=0.01,
        bf16=use_bf16,
        dataloader_num_workers=4,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_val_cosine_accuracy",
        greater_is_better=True,
        seed=SEED,
        logging_steps=50,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        loss=loss,
        evaluator=evaluator,
    )

    logger.info(
        "[%s] Fine-tuning | effective_batch=%d | mini_batch=%d | device=%s",
        model_name, EFFECTIVE_BATCH_SIZE, model_cfg.mini_batch_size, device,
    )
    trainer.train()
    model.save_pretrained(str(output_path))
    logger.info("[%s] Saved → %s", model_name, output_path)

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(rum_file: Path | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune encoder with HyRe + RUM")
    parser.add_argument(
        "--rum-file", type=Path, default=None,
        help="RUM hard negatives JSONL (из runner_up_mining.py). "
             "Если не задан — ищет data/rum_{model}.jsonl или использует No Fit как fallback.",
    )
    args = parser.parse_args()

    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Загружаем HyRe-индекс
    if not HYRE_OUTPUT.exists():
        raise FileNotFoundError(
            f"HyRe output not found: {HYRE_OUTPUT}\n"
            "Сначала запусти: python -m jobmatch.hyre.generate --include-test"
        )
    hyre_index = load_hyre_index(HYRE_OUTPUT)
    logger.info("HyRe index: %d jobs augmented", len(hyre_index))

    for model_name, model_cfg in MODELS.items():
        # RUM-файл: явный аргумент → data/rum_{model}.jsonl → None (fallback на No Fit)
        rum_path = args.rum_file or (Path("data") / f"rum_{model_name.replace('-hyre', '')}.jsonl")
        rum_index = None
        if rum_path and rum_path.exists():
            rum_index = load_rum_index(rum_path)
        else:
            logger.warning(
                "RUM file not found: %s — using No Fit резюме как hard negatives. "
                "Запусти runner_up_mining.py для лучшего качества.",
                rum_path,
            )

        logger.info("\n%s\nFine-Tuning: %s\n%s", "=" * 55, model_name, "=" * 55)
        finetune_model(model_name, model_cfg, hyre_index, rum_index)


if __name__ == "__main__":
    main()
