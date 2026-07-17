"""
Eval-фреймворк для сравнения моделей классификации резюме.

Использование:
    from jobmatch.evaluation.evaluator import run_eval

    def my_predict(resume: str, job: str) -> int:
        # Возвращает: 0 = No Fit, 1 = Potential Fit, 2 = Good Fit
        ...

    run_eval(predict_fn=my_predict, run_name="my-model-name")

Каждый вызов run_eval создаёт новый run в Langfuse с метриками:
  - На уровне каждой пары: correct (0/1), predicted_label (категория)
  - На уровне всего прогона: accuracy, f1_macro, f1 по каждому классу
"""

import csv
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

from dotenv import load_dotenv
from langfuse import Evaluation, Langfuse
from langfuse.experiment import ExperimentItemResult
from sklearn.metrics import accuracy_score, f1_score

from jobmatch.evaluation.dataset import LABELS, LANGFUSE_DATASET

LOGS_DIR = Path(__file__).parent.parent / "logs"

INT_TO_LABEL = {0: "No Fit", 1: "Potential Fit", 2: "Good Fit"}
LABEL_TO_INT = {v: k for k, v in INT_TO_LABEL.items()}

load_dotenv()


def run_eval(
    predict_fn: Callable[[str, str], int],
    run_name: str,
    model_name: Optional[str] = None,
    max_items: Optional[int] = None,
    item_ids: Optional[List[str]] = None,
    dataset_name: Optional[str] = None,
) -> None:
    """
    Прогоняет predict_fn по датасету в Langfuse и логирует метрики.

    Args:
        predict_fn:   Функция (resume, job) -> int | (int, str).
                      0 = No Fit, 1 = Potential Fit, 2 = Good Fit.
        run_name:     Название прогона в Langfuse.
        model_name:   Если указан, клеится к run_name.
        max_items:    Ограничить число примеров.
        item_ids:     Список конкретных id из датасета.
        dataset_name: Имя датасета в Langfuse (дефолт: LANGFUSE_DATASET).
    """
    if model_name:
        run_name = f"{run_name}__{model_name}"

    lf = Langfuse()

    dataset_name = dataset_name or LANGFUSE_DATASET
    print(f"Загрузка датасета '{dataset_name}' из Langfuse...")
    dataset = lf.get_dataset(dataset_name, fetch_items_page_size=100)

    if item_ids is not None:
        id_set = set(item_ids)
        data = [item for item in dataset.items if item.id in id_set]
    else:
        data = dataset.items[:max_items] if max_items is not None else dataset.items

    total = len(data)
    counter = 0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"{run_name}__{timestamp}.csv"
    LOGS_DIR.mkdir(exist_ok=True)
    log_rows = []

    def task(*, item, **kwargs):
        """Выполняет предсказание. predict_fn возвращает int (0/1/2) или tuple (int, summary_str)."""
        nonlocal counter
        inp = item.input
        resume = inp.get("resume") or inp.get("resume_text", "")
        job = inp.get("job") or inp.get("job_description_text", "")
        result = predict_fn(resume, job)

        label_int, summary = result if isinstance(result, tuple) else (result, "")

        predicted = INT_TO_LABEL.get(label_int, "No Fit")
        expected = item.expected_output
        correct = predicted == expected
        lf.update_current_span(
            name=run_name,
            metadata={
                "run_name": run_name,
                "predicted": predicted,
                "expected": expected,
                "correct": correct,
                "item_id": item.id,
            },
        )

        counter += 1
        status = "✓" if correct else "✗"
        print(
            f"  [{counter}/{total}] {item.id}  {status}  predicted={predicted!r}  expected={expected!r}"
        )
        if summary:
            print(f"    → {summary[:120]}")
        log_rows.append(
            {
                "id": item.id,
                "label": label_int,
                "predicted": predicted,
                "expected": expected,
                "correct": correct,
                "summary": summary,
            }
        )
        return predicted

    def correctness_evaluator(*, output, expected_output, **kwargs):
        """Оценивает корректность предсказания на уровне отдельного элемента."""
        is_correct = output == expected_output
        return [
            Evaluation(
                name="correct",
                value=1.0 if is_correct else 0.0,
                comment=f"predicted={output!r}, expected={expected_output!r}",
            ),
            Evaluation(
                name="predicted_label",
                value=output,
                data_type="CATEGORICAL",
            ),
        ]

    def run_metrics(*, item_results: List[ExperimentItemResult], **kwargs):
        """Вычисляет метрики на уровне всего прогона: accuracy, F1, ошибки."""

        y_true, y_pred = [], []
        for r in item_results:
            y_true.append(r.item.expected_output)
            pred = r.output if r.output in LABELS else "No Fit"
            y_pred.append(pred)

        acc = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )
        f1_per_class = f1_score(
            y_true, y_pred, labels=LABELS, average=None, zero_division=0
        )

        error_diffs = [
            abs(LABEL_TO_INT[t] - LABEL_TO_INT[p]) for t, p in zip(y_true, y_pred)
        ]
        big_errors = sum(1 for diff in error_diffs if diff == 2)
        medium_errors = sum(1 for diff in error_diffs if diff == 1)

        print(f"\n{'='*50}")
        print(f"Run: {run_name}")
        print(f"  Accuracy        : {acc:.4f}")
        print(f"  F1 macro        : {f1_macro:.4f}")
        for label, score in zip(LABELS, f1_per_class):
            print(f"  F1 {label:<16}: {score:.4f}")
        print(f"  Большие ошибки  : {big_errors}   (No Fit <-> Good Fit)")
        print(f"  Средние ошибки  : {medium_errors}  (Potential Fit <-> крайние)")
        print(f"{'='*50}\n")

        return [
            Evaluation(name="accuracy", value=round(acc, 4)),
            Evaluation(name="f1_macro", value=round(f1_macro, 4)),
            Evaluation(name="f1_good_fit", value=round(float(f1_per_class[0]), 4)),
            Evaluation(name="f1_potential_fit", value=round(float(f1_per_class[1]), 4)),
            Evaluation(name="f1_no_fit", value=round(float(f1_per_class[2]), 4)),
            Evaluation(
                name="big_errors",
                value=big_errors,
                comment="No Fit <-> Good Fit (разница в 2 класса)",
            ),
            Evaluation(
                name="medium_errors",
                value=medium_errors,
                comment="Potential Fit <-> крайние классы (разница в 1 класс)",
            ),
        ]

    lf.run_experiment(
        name="resume-job-fit",
        run_name=run_name,
        data=data,
        task=task,
        evaluators=[correctness_evaluator],
        run_evaluators=[run_metrics],
    )

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "label", "predicted", "expected", "correct", "summary"]
        )
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Лог сохранён: {log_path}")
