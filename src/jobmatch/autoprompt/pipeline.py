"""
Пайплайн автопромптинга для LLM-судьи JobMatch.

Алгоритм:
  1. 100 семплов из train_500 с распределением 1:1:2 (good:potential:no_fit = 25:25:50)
  2. Порядок: Good Fit → Potential Fit → No Fit
  3. Старт: system-часть prompt3-autoprompt (без few-shots)
  4. Для каждого семпла (последовательно):
     a. LLM предсказывает класс с текущим промптом
     b. Если верно  — просим улучшить для большей уверенности
     c. Если неверно — просим исправить (сообщаем правильный ответ)
     d. Модель возвращает полный новый системный промпт
     e. Следующий семпл использует обновлённый промпт

Запуск: python -m jobmatch.autoprompt.pipeline
"""

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse._client.observe import observe
import openai
from sklearn.metrics import f1_score

from jobmatch import config
from jobmatch.schemas import JudgeResponse
from jobmatch.prompts.registry import _DEFAULTS

load_dotenv()

PROVIDER = os.getenv("PROVIDER", "hydragpt")
RUN_NAME = os.getenv("RUN_NAME", "autopromptv1")
RANDOM_SEED = 42

_PROVIDER_CONFIG = {
    "hydragpt": {
        "api_key": config.OPENAI_API_KEY,
        "base_url": config.OPENAI_BASE_URL,
        "default_model": config.MODEL_NAME or "kimi-k2p6",
    },
    "openrouter": {
        "api_key": os.getenv("OPENROUTER_KEY"),
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "google/gemini-2.0-flash-lite-001",
    },
}

_cfg = _PROVIDER_CONFIG.get(PROVIDER, _PROVIDER_CONFIG["hydragpt"])
MODEL = os.getenv("MODEL_NAME", _cfg["default_model"])

LABEL_TO_INT = {"Good Fit": 2, "Potential Fit": 1, "No Fit": 0}
INT_TO_LABEL = {2: "Good Fit", 1: "Potential Fit", 0: "No Fit"}
LABEL_IDS = list(LABEL_TO_INT.values())

langfuse = Langfuse(
    public_key=config.LANGFUSE_PUBLIC_KEY,
    secret_key=config.LANGFUSE_SECRET_KEY,
    host=config.LANGFUSE_HOST,
)

client = config.lazy(lambda: openai.OpenAI(api_key=_cfg["api_key"],
    base_url=_cfg["base_url"],
    timeout=120,))
INIT_SYSTEM_PROMPT: str = _DEFAULTS["prompt3-autoprompt"][0]["content"]

_REFINE_CORRECT = (
    "Ответ ВЕРНЫЙ (предсказано: {predicted}, ожидалось: {expected}).\n"
    "Что можно улучшить в системном промпте, чтобы модель давала такие ответы ещё увереннее "
    "на похожих примерах?\n"
    "Верни ТОЛЬКО полный исправленный системный промпт — без пояснений, заголовков и markdown."
)

_REFINE_WRONG = (
    "Ответ НЕВЕРНЫЙ. Предсказано: «{predicted}». Правильный ответ: «{expected}».\n"
    "Что нужно исправить в системном промпте, чтобы модель правильно классифицировала "
    "такие примеры?\n"
    "Верни ТОЛЬКО полный исправленный системный промпт — без пояснений, заголовков и markdown."
)


_RETRY_DELAYS = [3, 6, 12, 24, 48]
_TRANSIENT_ERRORS = ("connection", "timeout", "rate limit", "502", "503", "504")


def _call_with_retry(fn, *args, **kwargs):
    """Вызывает fn с экспоненциальным backoff при connection-ошибках."""
    for attempt, delay in enumerate(_RETRY_DELAYS, start=1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            is_transient = any(k in msg for k in _TRANSIENT_ERRORS)
            if not is_transient or attempt >= len(_RETRY_DELAYS):
                raise
            print(f"    [retry {attempt}/{len(_RETRY_DELAYS)}] {exc} — ждём {delay}с...")
            time.sleep(delay)


def _make_context_message(resume: str, job: str) -> str:
    return (
        f"## Описание вакансии\n{job}\n\n"
        f"## Резюме кандидата\n{resume}\n\n"
        "Верни JSON с двумя полями: "
        "\"label\" (одно из: \"Good Fit\", \"Potential Fit\", \"No Fit\") "
        "и \"summary\" (1-2 предложения обоснования на русском). "
        "Только реальные значения, не описание схемы."
    )


def _make_predict_messages(system_prompt: str, resume: str, job: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _make_context_message(resume, job)},
    ]


_LABEL_NORMALIZE = {
    "good fit": "Good Fit",
    "potential fit": "Potential Fit",
    "no fit": "No Fit",
}


_LABEL_FIELD_ALIASES = ("label", "class", "fit", "classification", "result", "category", "decision", "verdict", "match")
_SUMMARY_FIELD_ALIASES = ("summary", "reason", "reasoning", "explanation", "justification", "comment")


def _extract_field(data: dict, aliases: tuple, default: str = "") -> str:
    """Извлекает значение первого найденного поля из списка альтернативных имён."""
    for key in aliases:
        if key in data:
            return data[key]
    return default


def _extract_label(data: dict) -> str:
    """Извлекает значение label из ответа моделью с несколькими fallback-стратегиями."""
    # Стратегия 1: стандартные имена полей
    label_val = _extract_field(data, _LABEL_FIELD_ALIASES)
    if label_val:
        return label_val

    # Стратегия 2: формат {"name": "label", "value": "Good Fit"}
    if data.get("name") in _LABEL_FIELD_ALIASES and "value" in data:
        return data["value"]

    # Стратегия 3: ищем валидный лейбл среди строковых значений словаря
    for v in data.values():
        if isinstance(v, str) and v.lower().strip() in _LABEL_NORMALIZE:
            return v

    raise ValueError(f"Не найдено поле label в ответе: {list(data.keys())}")


def _parse_judge(content: str) -> JudgeResponse:
    """Парсит ответ модели: управляющие символы, массив, произвольные поля, регистр label."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", content)
    data = json.loads(cleaned)
    if isinstance(data, list):
        data = data[0]

    if "example" in data and isinstance(data["example"], dict):
        data = data["example"]

    label_val = _extract_label(data)
    summary_val = _extract_field(data, _SUMMARY_FIELD_ALIASES, default="")
    label_norm = _LABEL_NORMALIZE.get(str(label_val).lower().strip(), label_val)
    return JudgeResponse.model_validate({"label": label_norm, "summary": summary_val})


def _predict(system_prompt: str, resume: str, job: str) -> tuple[int, str]:
    """Шаг 1: предсказание класса с текущим системным промптом."""
    def _do():
        response = client.chat.completions.create(
            model=MODEL,
            messages=_make_predict_messages(system_prompt, resume, job),
            response_format={"type": "json_object"},
            temperature=0,
        )
        parsed = _parse_judge(response.choices[0].message.content)
        return LABEL_TO_INT[parsed.label], parsed.summary
    return _call_with_retry(_do)


def _refine(
    system_prompt: str,
    resume: str,
    job: str,
    predicted: str,
    expected: str,
    is_correct: bool,
) -> str:
    """Шаг 2: запрос на улучшение промпта по обратной связи."""
    feedback = (_REFINE_CORRECT if is_correct else _REFINE_WRONG).format(
        predicted=predicted, expected=expected
    )
    def _do():
        messages = _make_predict_messages(system_prompt, resume, job)
        messages.extend([
            {"role": "assistant", "content": json.dumps({"label": predicted, "summary": ""}, ensure_ascii=False)},
            {"role": "user", "content": feedback},
        ])
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    return _call_with_retry(_do)


def _validate_prompt(candidate: str, resume: str, job: str, fallback: str) -> str:
    """Проверяет, что кандидат производит валидный JSON-ответ судьи, иначе откатывается."""
    try:
        _predict(candidate, resume, job)
        return candidate
    except Exception as exc:
        print(f"    [rollback] новый промпт сломан ({exc!s:.80}), откат на предыдущий")
        return fallback


@observe()
def process_sample(
    sid: str,
    resume: str,
    job: str,
    true_label: int,
    system_prompt: str,
    step_idx: int,
) -> tuple[dict, str]:
    """
    Обрабатывает один семпл: предсказание → рефайнинг промпта.
    Возвращает (result_dict, new_system_prompt).
    """
    true_str = INT_TO_LABEL[true_label]

    langfuse.update_current_span(
        name=f"{RUN_NAME}-step{step_idx}",
        metadata={
            "sample_id": sid,
            "true_label": true_str,
            "step": step_idx,
        },
    )

    try:
        pred_int, summary = _predict(system_prompt, resume, job)
        pred_str = INT_TO_LABEL[pred_int]
        is_correct = pred_int == true_label

        langfuse.score_current_trace(
            name="correct",
            value=float(is_correct),
            comment=f"pred={pred_str!r} true={true_str!r}",
        )

        candidate_prompt = _refine(
            system_prompt=system_prompt,
            resume=resume,
            job=job,
            predicted=pred_str,
            expected=true_str,
            is_correct=is_correct,
        )

        new_prompt = _validate_prompt(candidate_prompt, resume, job, fallback=system_prompt)

        langfuse.update_current_span(
            metadata={
                "predicted": pred_str,
                "expected": true_str,
                "correct": is_correct,
                "prompt_length_before": len(system_prompt),
                "prompt_length_after": len(new_prompt),
                "prompt_rolled_back": new_prompt is system_prompt,
            },
        )

        return {
            "id": sid,
            "true": true_label,
            "pred": pred_int,
            "pred_str": pred_str,
            "true_str": true_str,
            "correct": is_correct,
            "summary": summary,
        }, new_prompt

    except Exception as exc:
        print(f"  ERROR: {exc}")
        return {"id": sid, "true": true_label, "pred": -1, "error": str(exc)}, system_prompt


def main() -> None:
    train = pd.read_csv("data/train.csv")
    ids_df = pd.read_csv("data/train_500_stratified_ids.csv")

    id_col = ids_df["id"] if "id" in ids_df.columns else ids_df.iloc[:, 0]
    val_ids = set(id_col.astype(str))

    train["label_int"] = train["label"].map(LABEL_TO_INT)

    val_df = train[train["id"].astype(str).isin(val_ids)].copy()
    rest_df = train[~train["id"].astype(str).isin(val_ids)].copy()

    def _sample_by_label(df: pd.DataFrame, label_id: int, n: int) -> pd.DataFrame:
        """Извлекает и семплирует n примеров с заданным label_id."""
        return df[df["label_int"] == label_id].sample(n=n, random_state=RANDOM_SEED)

    good_df = _sample_by_label(val_df, 2, 25)
    potential_df = _sample_by_label(val_df, 1, 25)
    nofit_df = _sample_by_label(val_df, 0, 50)
    extra_good_df = _sample_by_label(rest_df, 2, 25)

    sample_df = pd.concat([good_df, potential_df, nofit_df, extra_good_df]).reset_index(drop=True)

    print(f"Model  : {MODEL}")
    print(f"Run    : {RUN_NAME}")
    print(f"N      : {len(sample_df)}  (Good={len(good_df)}+{len(extra_good_df)} extra, Potential={len(potential_df)}, NoFit={len(nofit_df)})")
    print(f"Prompt : prompt3-autoprompt (system only, {len(INIT_SYSTEM_PROMPT)} chars)\n")

    current_prompt = INIT_SYSTEM_PROMPT
    results: list[dict] = []
    prompt_history: list[str] = [current_prompt]
    out_dir = Path("autoprompt_results")

    for i, (_, row) in enumerate(sample_df.iterrows()):
        sid = str(row["id"])
        true_label = int(row["label_int"])

        print(f"[{i+1:3d}/{len(sample_df)}] {sid}  true={INT_TO_LABEL[true_label]!r}")

        result, new_prompt = process_sample(
            sid=sid,
            resume=str(row["resume_text"]),
            job=str(row["job_description_text"]),
            true_label=true_label,
            system_prompt=current_prompt,
            step_idx=i + 1,
        )

        results.append(result)
        current_prompt = new_prompt
        prompt_history.append(current_prompt)

        out_dir.mkdir(exist_ok=True)
        (out_dir / "current_prompt.txt").write_text(current_prompt, encoding="utf-8")

        if result.get("pred") != -1:
            mark = "✓" if result["correct"] else "✗"
            print(f"         {mark} pred={result['pred_str']!r}")
        else:
            print(f"         ✗ ERROR: {result.get('error', '?')[:80]}")

        time.sleep(1)

    ok = [r for r in results if r.get("pred") != -1]

    print(f"\n{'='*55}")
    print(f"Run: {RUN_NAME}")
    if ok:
        y_true = [r["true"] for r in ok]
        y_pred = [r["pred"] for r in ok]
        acc = sum(r["correct"] for r in ok) / len(ok)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1 macro : {f1:.4f}")
        f1_per = f1_score(y_true, y_pred, labels=LABEL_IDS, average=None, zero_division=0)
        for lbl, score in zip(LABEL_IDS, f1_per):
            print(f"  F1 {INT_TO_LABEL[lbl]:<16}: {score:.4f}")

    errors = len(results) - len(ok)
    if errors:
        print(f"  Errors   : {errors}/{len(results)}")
    print(f"{'='*55}\n")

    out_dir.mkdir(exist_ok=True)

    final_path = out_dir / "final_prompt.txt"
    final_path.write_text(current_prompt, encoding="utf-8")
    print(f"Финальный промпт → {final_path}")

    history_path = out_dir / "prompt_history.jsonl"
    with history_path.open("w", encoding="utf-8") as f:
        for step, prompt in enumerate(prompt_history):
            f.write(json.dumps({"step": step, "prompt": prompt}, ensure_ascii=False) + "\n")
    print(f"История промптов → {history_path}")

    langfuse.flush()


if __name__ == "__main__":
    main()
