from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langfuse import Langfuse

load_dotenv()

HF_DATASET = "niktigerbill/resume-job-description-fit-ru"
LANGFUSE_DATASET = "resume-job-fit-ru"
LANGFUSE_TRAIN_DATASET = "resume-job-fit-val-501"   # 501 стратифицированный val-сплит
LANGFUSE_TEST_DATASET = "resume-job-fit-test"        # test.csv — не использовать до финала
LABELS = ["Good Fit", "Potential Fit", "No Fit"]

DATA_DIR = Path(__file__).parent.parent / "data"


def _upload_dataset_items(lf: Langfuse, dataset_name: str, items, is_dataframe: bool = False) -> tuple[int, int]:
    """
    Вспомогательная функция для загрузки элементов в датасет.
    Возвращает кортеж (загружено, пропущено).
    """
    uploaded = 0
    skipped = 0
    total = len(items)

    for i, item in enumerate(items):
        try:
            if is_dataframe:
                _, row = item
                resume = row["resume_text"]
                job = row["job_description_text"]
                item_id = row["id"]
                metadata = {"split": "train"}
            else:
                resume = item["resume_text"]
                job = item["job_description_text"]
                item_id = item["id"]
                metadata = {"split": item.get("split", "test")}

            lf.create_dataset_item(
                dataset_name=dataset_name,
                id=item_id,
                input={
                    "resume": resume,
                    "job": job,
                },
                expected_output=item["label"],
                metadata=metadata,
            )
            uploaded += 1
        except Exception as e:
            skipped += 1

        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f"  {i + 1}/{total} обработано...")

    return uploaded, skipped


def upload_to_langfuse(split: str = "test") -> None:
    """
    Загружает тестовый сплит из HuggingFace в Langfuse Dataset.
    Запускать ОДИН РАЗ — перед первым запуском eval.
    """
    from datasets import load_dataset

    print("Подключение к Langfuse...")
    lf = Langfuse()

    print(f"Создание датасета '{LANGFUSE_DATASET}'...")
    lf.create_dataset(
        name=LANGFUSE_DATASET,
        description=(
            "Пары резюме + вакансия с метками Good Fit / Potential Fit / No Fit. "
            f"Источник: {HF_DATASET}, split={split}"
        ),
    )

    print(f"Загрузка датасета с HuggingFace ({HF_DATASET})...")
    ds = load_dataset(HF_DATASET, split=split)
    print(f"Получено {len(ds)} примеров. Загружаем в Langfuse...")

    uploaded, skipped = _upload_dataset_items(lf, LANGFUSE_DATASET, ds)
    print(f"Готово. Загружено: {uploaded}, пропущено (уже есть): {skipped}")
    print(f"Датасет '{LANGFUSE_DATASET}' доступен в Langfuse.")


def upload_train_sample(ids_csv: str = "train_500_stratified_ids.csv") -> None:
    """
    Загружает стратифицированный val-сэмпл (501 элемент) в Langfuse.
    IDs берёт из data/<ids_csv>.
    Запускать ОДИН РАЗ перед тестированием на val-выборке.
    """
    lf = Langfuse()

    print(f"Создание датасета '{LANGFUSE_TRAIN_DATASET}'...")
    try:
        lf.create_dataset(
            name=LANGFUSE_TRAIN_DATASET,
            description="Стратифицированный val-сплит (501 сэмпл) для отладки и валидации промптов.",
        )
    except Exception:
        print(f"Датасет '{LANGFUSE_TRAIN_DATASET}' уже существует, добавляем элементы...")

    ids_path = DATA_DIR / ids_csv
    ids = set(pd.read_csv(ids_path)["id"].astype(str))

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    df = train_df[train_df["id"].isin(ids)]
    print(f"Загружаем {len(df)} сэмплов из train...")

    uploaded, skipped = _upload_dataset_items(lf, LANGFUSE_TRAIN_DATASET, df.iterrows(), is_dataframe=True)

    lf.flush()
    print(f"Готово. Загружено: {uploaded}, пропущено (уже есть): {skipped}")
    print(f"Датасет '{LANGFUSE_TRAIN_DATASET}' доступен в Langfuse.")


if __name__ == "__main__":
    upload_train_sample()
