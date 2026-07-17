# Данные

Полный датасет в репозитории не хранится — `train.csv` весит около 90 МБ.
Здесь только то, что нужно для навигации и воспроизведения.

## Что лежит здесь

| Файл | Что это |
|---|---|
| `sample.csv` | 21 пара (по 7 на класс) из train — чтобы посмотреть формат, не качая датасет |
| `train_500_stratified_ids.csv` | 501 стратифицированный ID для val-сплита: на нём гонялись итерации промптов |

## Как забрать полный датасет

```python
from datasets import load_dataset

ds = load_dataset("niktigerbill/resume-job-description-fit-ru")
ds["train"].to_pandas().to_csv("data/train.csv", index=False)
ds["test"].to_pandas().to_csv("data/test.csv", index=False)
```

Русскоязычный перевод [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit),
выполненный через LLM. Train — 6241 пара, test — 1759.

## Формат

| Колонка | Тип | Описание |
|---|---|---|
| `id` | str | `train_123` / `test_456` |
| `resume_text` | str | текст резюме |
| `job_description_text` | str | описание вакансии |
| `label` | str | `Good Fit` / `Potential Fit` / `No Fit` |

Внутри кода метки маппятся в целые: `No Fit` → 0, `Potential Fit` → 1, `Good Fit` → 2
(`jobmatch.config.LABEL_MAP`).

## Особенности, о которых стоит знать заранее

**Непереведённые тексты.** Перевод делался LLM и местами не сработал — встречаются пары,
где резюме осталось на английском, а вакансия на русском. Первая же строка `sample.csv` —
ровно такой случай.

**Артефакты парсинга.** Склеенные слова (`ProfileSecure a position...`), потерянные
переносы, слипшиеся заголовки разделов.

**Дисбаланс классов.** На train: No Fit 3143 / Potential Fit 1556 / Good Fit 1542 —
класс No Fit вдвое больше остальных.

**Качество исходной разметки.** Примерно 40% меток не выдерживают проверки, причём
хуже всего класс Good Fit — 74% его меток не подтвердились при аудите. Подробности
и цифры — в [../docs/RESULTS.md](../docs/RESULTS.md). Для воспроизведения аудита:
`python -m jobmatch.relabel.check_good_fit`.

## Исправленная разметка

Скрипты в `jobmatch.relabel` строят исправленную версию (`test_raw_corrected.csv`).
Она не публикуется — воспроизводится из исходного датасета скриптами аудита.
