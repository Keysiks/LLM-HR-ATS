import csv
from pathlib import Path

TEST_DATASETS_DIR = Path(__file__).parent.parent / "test_datasets"


def load_ids_from_csv(filename: str) -> list[str]:
    """
    Читает CSV с колонкой 'id' из папки test_datasets.

    Пример:
        ids = load_ids_from_csv("hard_samples_500_ids.csv")
        run_eval(predict_fn=predict, run_name="hard-samples", item_ids=ids)
    """
    path = TEST_DATASETS_DIR / filename
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row["id"] for row in reader]
