"""
Тюнинг порогов гибридного пайплайна на val-500 без LLM-вызовов.

Для каждой комбинации (threshold, anti_threshold) показывает:
- сколько % уходит в MLP vs LLM
- F1 macro MLP на уверенной части
- количество больших ошибок от MLP

Запуск:
    python -m jobmatch.hybrid.tune
    python -m jobmatch.hybrid.tune --model bge-m3-confit
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from jobmatch.hybrid.pipeline import (
    AVAILABLE_MODELS,
    EMBEDDINGS_DIR,
    LABEL_MAP_INT,
    HybridPipeline,
    _build_features,
)
from jobmatch import config


def load_val_data(model_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Загружает эмбеддинги и метки val-500 сэмплов."""
    val_ids_path = config.DATA_DIR / "train_500_stratified_ids.csv"
    val_ids = set(pd.read_csv(val_ids_path)["id"].astype(str))

    train_df = pd.read_csv(config.DATA_DIR / "train.csv")
    val_df = train_df[train_df["id"].astype(str).isin(val_ids)].reset_index(drop=True)

    res_all = np.load(EMBEDDINGS_DIR / f"{model_name}_train_resume.npy")
    vac_all = np.load(EMBEDDINGS_DIR / f"{model_name}_train_vacancy.npy")

    # Находим индексы val-сэмплов в train.csv
    val_mask = train_df["id"].astype(str).isin(val_ids).values
    res_val = res_all[val_mask]
    vac_val = vac_all[val_mask]

    y_val = val_df["label"].map(LABEL_MAP_INT).fillna(0).astype(int).values
    return res_val, vac_val, y_val


def tune(model_name: str) -> None:
    print(f"\n{'='*65}")
    print(f"Model: {model_name}")
    print(f"{'='*65}")

    # Строим MLP (исключая val из трейна)
    pipeline = HybridPipeline(
        model_name=model_name,
        threshold=0.8,
        anti_threshold=0.10,
        exclude_val=True,
    )

    res_val, vac_val, y_val = load_val_data(model_name)
    X_val = _build_features(res_val, vac_val)

    probs = pipeline._mlp.predict_proba(X_val)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    opposite = np.where(preds == 0, probs[:, 2], probs[:, 0])

    n_total = len(y_val)

    print(f"\n{'threshold':>10} {'anti':>6} {'→MLP%':>7} {'→LLM%':>7} "
          f"{'F1_mlp':>8} {'bigE_mlp':>9} {'bigE_rate':>10}")
    print("-" * 65)

    thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    antis = [0.05, 0.10, 0.15, 0.20]

    best_f1 = 0
    best_cfg = None

    for thr in thresholds:
        for anti in antis:
            mlp_mask = (confs >= thr) & np.isin(preds, [0, 2]) & (opposite < anti)

            n_mlp = mlp_mask.sum()
            n_llm = n_total - n_mlp

            if n_mlp == 0:
                continue

            y_mlp_true = y_val[mlp_mask]
            y_mlp_pred = preds[mlp_mask]

            f1 = f1_score(y_mlp_true, y_mlp_pred, average="macro", zero_division=0)
            big_errors = int(np.sum(np.abs(y_mlp_true - y_mlp_pred) == 2))
            big_rate = 100 * big_errors / n_mlp

            if f1 > best_f1:
                best_f1 = f1
                best_cfg = (thr, anti)
                marker = " ◄"
            else:
                marker = ""

            print(f"{thr:>10.2f} {anti:>6.2f} {100*n_mlp/n_total:>6.1f}% "
                  f"{100*n_llm/n_total:>6.1f}% {f1:>8.4f} {big_errors:>9d} "
                  f"{big_rate:>9.1f}%{marker}")

    print(f"\nMLP-only (no routing): F1={f1_score(y_val, preds, average='macro', zero_division=0):.4f}")
    if best_cfg:
        print(f"Лучшая конфигурация для MLP-части: threshold={best_cfg[0]}, anti={best_cfg[1]}")
        print(f"  → Рекомендую эти значения для evaluate_test.py")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.getenv("EMB_MODEL", "bge-m3-confit"),
        choices=AVAILABLE_MODELS,
    )
    args = parser.parse_args()

    tune(args.model)
