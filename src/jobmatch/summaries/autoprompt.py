"""
Автопромптинг на суммаризированном датасете (summaries-train).

Старт: минимальный промпт без правил.
Kimi-k2p6 получает максимальную свободу в правке промпта.
100 семплов: 25 Good Fit + 25 Potential Fit + 50 No Fit, в таком порядке.

Запуск:
  RUN_NAME=autoprompt-summaries-v1 python -m jobmatch.summaries.autoprompt
"""

import json
import os
import random
import re
import time
from pathlib import Path

import openai
from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse._client.observe import observe
from sklearn.metrics import f1_score

from jobmatch import config
from jobmatch.schemas import JudgeResponse

load_dotenv()

MODEL       = os.getenv("MODEL_NAME", "kimi-k2p6")
RUN_NAME    = os.getenv("RUN_NAME", "autoprompt-summaries-v1")
DATASET     = os.getenv("DATASET", "summaries-train")
RANDOM_SEED = 42

LABEL_TO_INT = {"Good Fit": 2, "Potential Fit": 1, "No Fit": 0}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}
_LABEL_NORMALIZE = {"good fit": "Good Fit", "potential fit": "Potential Fit", "no fit": "No Fit"}
_LABEL_ALIASES   = ("label", "class", "fit", "classification", "result", "decision", "verdict")

langfuse = Langfuse(
    public_key=config.LANGFUSE_PUBLIC_KEY,
    secret_key=config.LANGFUSE_SECRET_KEY,
    host=config.LANGFUSE_HOST,
)

client = config.lazy(lambda: openai.OpenAI(api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL,
    timeout=120,))
# ─── Стартовый промпт — минимальный ──────────────────────────────────────────

INIT_SYSTEM_PROMPT = """\
Ты HR-рекрутер. Оцени соответствие резюме вакансии.

Выбери один из трёх классов:
• Good Fit — кандидат подходит для этой роли
• Potential Fit — кандидат частично подходит или есть существенные пробелы
• No Fit — кандидат не подходит для этой роли

Отвечай строго JSON: {"label": "Good Fit" | "Potential Fit" | "No Fit", "summary": "1-2 предложения на русском"}
"""

# ─── Рефайн-инструкции — максимальная свобода ────────────────────────────────

_REFINE_CORRECT = """\
Ответ ВЕРНЫЙ (предсказано: {predicted}, ожидалось: {expected}).

Улучши системный промпт — можешь полностью переформулировать, добавить или убрать правила, \
изменить структуру, добавить примеры логики рассуждений, ввести эвристики. \
Цель: чтобы модель давала такие ответы увереннее и на похожих примерах не ошибалась.

Верни только полный текст нового системного промпта.\
"""

_REFINE_WRONG = """\
Ответ НЕВЕРНЫЙ. Предсказано: «{predicted}». Правильный ответ: «{expected}».

Переработай системный промпт чтобы избежать таких ошибок. \
Можешь кардинально изменить структуру, добавить явные правила разграничения классов, \
примеры логики, запреты на ошибочные паттерны — всё что считаешь нужным.

Верни только полный текст нового системного промпта.\
"""

# ─── Утилиты ─────────────────────────────────────────────────────────────────

_RETRY_DELAYS = [3, 6, 12, 24, 48]


def _call_with_retry(fn):
    for attempt, delay in enumerate(_RETRY_DELAYS, start=1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            transient = any(k in msg for k in ("connection", "timeout", "rate limit", "502", "503", "504"))
            if not transient or attempt == len(_RETRY_DELAYS):
                raise
            print(f"    [retry {attempt}/{len(_RETRY_DELAYS)}] {exc} — ждём {delay}с...")
            time.sleep(delay)


def _normalize_expected(v) -> str:
    if isinstance(v, dict):
        v = v.get("label", v.get("class", -1))
    if isinstance(v, int) and v in INT_TO_LABEL:
        return INT_TO_LABEL[v]
    if isinstance(v, str) and v.isdigit() and int(v) in INT_TO_LABEL:
        return INT_TO_LABEL[int(v)]
    if isinstance(v, str):
        return _LABEL_NORMALIZE.get(v.lower().strip(), v)
    return str(v)


def _parse_response(content: str) -> tuple[int, str]:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", content)
    data = json.loads(cleaned)
    if isinstance(data, list):
        data = data[0]
    if "example" in data and isinstance(data["example"], dict):
        data = data["example"]

    # Ищем label в порядке приоритета
    raw = _extract_label(data)
    if not raw:
        raise ValueError(f"label not found: {list(data.keys())}")

    label = _LABEL_NORMALIZE.get(raw.lower().strip(), raw)
    summary = _extract_summary(data)

    parsed = JudgeResponse.model_validate({"label": label, "summary": summary})
    return LABEL_TO_INT[parsed.label], parsed.summary


def _extract_label(data: dict) -> str:
    """Извлекает label из разных форматов ответа."""
    if "name" in data and "value" in data and str(data["name"]).lower() in _LABEL_ALIASES:
        return str(data["value"])

    for key in _LABEL_ALIASES:
        if key in data:
            return str(data[key])

    for v in data.values():
        if isinstance(v, str) and v.lower().strip() in _LABEL_NORMALIZE:
            return v

    return ""


def _extract_summary(data: dict) -> str:
    """Извлекает summary из разных форматов ответа."""
    for key in ("summary", "reason", "reasoning", "explanation", "justification"):
        if key in data:
            return str(data[key])
    return ""


def _make_user_msg(resume: str, job: str) -> str:
    return (
        f"## Описание вакансии\n{job}\n\n"
        f"## Резюме кандидата\n{resume}\n\n"
        'Верни JSON: {"label": "Good Fit" | "Potential Fit" | "No Fit", "summary": "..."}'
    )


# ─── LLM-вызовы ──────────────────────────────────────────────────────────────

def _predict(system_prompt: str, resume: str, job: str) -> tuple[int, str]:
    def _do():
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _make_user_msg(resume, job)},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return _parse_response(resp.choices[0].message.content)
    return _call_with_retry(_do)


def _refine(system_prompt: str, resume: str, job: str,
            predicted: str, expected: str, is_correct: bool) -> str:
    tpl = _REFINE_CORRECT if is_correct else _REFINE_WRONG
    feedback = tpl.format(predicted=predicted, expected=expected)

    def _do():
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _make_user_msg(resume, job)},
                {"role": "assistant", "content": json.dumps(
                    {"label": predicted, "summary": ""}, ensure_ascii=False)},
                {"role": "user", "content": feedback},
            ],
            temperature=0.5,
        )
        return resp.choices[0].message.content.strip()
    return _call_with_retry(_do)


def _validate_prompt(candidate: str, resume: str, job: str, fallback: str) -> str:
    try:
        _predict(candidate, resume, job)
        return candidate
    except Exception as exc:
        print(f"    [rollback] промпт сломан ({str(exc)[:60]}), откат")
        return fallback


# ─── Основной шаг ────────────────────────────────────────────────────────────

@observe()
def process_sample(sid: str, resume: str, job: str,
                   true_label: int, system_prompt: str, step_idx: int) -> tuple[dict, str]:
    langfuse.update_current_span(
        name=f"{RUN_NAME}-step{step_idx}",
        metadata={"sample_id": sid, "true_label": INT_TO_LABEL[true_label], "step": step_idx},
    )
    true_str = INT_TO_LABEL[true_label]
    try:
        pred_int, summary = _predict(system_prompt, resume, job)
        pred_str = INT_TO_LABEL[pred_int]
        is_correct = pred_int == true_label

        langfuse.score_current_trace(
            name="correct",
            value=float(is_correct),
            comment=f"pred={pred_str!r} true={true_str!r}",
        )

        candidate  = _refine(system_prompt, resume, job, pred_str, true_str, is_correct)
        new_prompt = _validate_prompt(candidate, resume, job, fallback=system_prompt)

        langfuse.update_current_span(metadata={
            "predicted": pred_str, "expected": true_str, "correct": is_correct,
            "prompt_len_before": len(system_prompt), "prompt_len_after": len(new_prompt),
            "rolled_back": new_prompt is system_prompt,
        })

        return {
            "id": sid, "true": true_label, "pred": pred_int,
            "pred_str": pred_str, "true_str": true_str,
            "correct": is_correct, "summary": summary,
        }, new_prompt

    except Exception as exc:
        print(f"  ERROR: {exc}")
        return {"id": sid, "true": true_label, "pred": -1, "error": str(exc)}, system_prompt


# ─── Загрузка датасета ───────────────────────────────────────────────────────

def _load_samples() -> list[dict]:
    print(f"Загрузка датасета '{DATASET}' из Langfuse...")
    ds = langfuse.get_dataset(DATASET, fetch_items_page_size=100)
    samples = []
    for item in ds.items:
        label_str = _normalize_expected(item.expected_output)
        if label_str not in LABEL_TO_INT:
            continue
        inp    = item.input
        resume = inp.get("resume") or inp.get("resume_text", "")
        job    = inp.get("job") or inp.get("job_description_text", "")
        samples.append({
            "id": item.id,
            "resume": resume,
            "job": job,
            "label_int": LABEL_TO_INT[label_str],
        })
    return samples


# ─── Точка входа ─────────────────────────────────────────────────────────────

def main() -> None:
    samples = _load_samples()
    print(f"Загружено {len(samples)} валидных примеров")

    by_label: dict[int, list] = {0: [], 1: [], 2: []}
    for s in samples:
        by_label[s["label_int"]].append(s)

    random.seed(RANDOM_SEED)
    ordered = (
        random.sample(by_label[2], 25) +
        random.sample(by_label[1], 25) +
        random.sample(by_label[0], 50)
    )

    print(f"Model  : {MODEL}")
    print(f"Run    : {RUN_NAME}")
    print(f"N      : 100 (Good=25, Potential=25, NoFit=50)")
    print(f"Prompt : минимальный стартовый ({len(INIT_SYSTEM_PROMPT)} chars)\n")

    out_dir      = Path("autoprompt_results")
    out_dir.mkdir(exist_ok=True)
    history_path = out_dir / "summaries_prompt_history.jsonl"
    current_path = out_dir / "summaries_current_prompt.txt"
    final_path   = out_dir / "summaries_final_prompt.txt"

    current_prompt = INIT_SYSTEM_PROMPT
    results: list[dict] = []
    prompt_history = [{"step": 0, "prompt": current_prompt}]

    for i, sample in enumerate(ordered):
        sid        = sample["id"]
        true_label = sample["label_int"]
        print(f"[{i+1:3d}/100] {sid}  true={INT_TO_LABEL[true_label]!r}")

        result, new_prompt = process_sample(
            sid=sid, resume=sample["resume"], job=sample["job"],
            true_label=true_label, system_prompt=current_prompt, step_idx=i + 1,
        )
        results.append(result)
        current_prompt = new_prompt
        prompt_history.append({"step": i + 1, "prompt": current_prompt})
        current_path.write_text(current_prompt, encoding="utf-8")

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
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        acc = sum(r["correct"] for r in ok) / len(ok)
        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1 macro : {f1:.4f}")
        f1_per = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
        for lbl, score in zip([0, 1, 2], f1_per):
            print(f"  F1 {INT_TO_LABEL[lbl]:<16}: {score:.4f}")
    if len(results) > len(ok):
        print(f"  Errors   : {len(results)-len(ok)}/{len(results)}")
    print(f"{'='*55}")

    final_path.write_text(current_prompt, encoding="utf-8")

    # Сохраняем всю историю промптов
    with history_path.open("w", encoding="utf-8") as f:
        for entry in prompt_history:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nФинальный промпт  → {final_path}")
    print(f"История промптов  → {history_path}")
    print(f"Текущий (live)    → {current_path}")

    langfuse.flush()


if __name__ == "__main__":
    main()
