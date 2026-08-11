from __future__ import annotations

import re


def mmlu_match(gold: str, prediction: str) -> bool:
    gold_match = re.search(r"[ABCD]", gold.upper())
    prediction_matches = re.findall(r"[ABCD]", prediction.upper())
    return bool(gold_match and prediction_matches and gold_match.group(0) == prediction_matches[-1])


def gsm8k_numeric(gold: str, prediction: str) -> bool:
    gold_value = re.sub(r"[^\d.\-]", "", gold)
    values = re.findall(r"-?\d+(?:\.\d+)?", prediction)
    if not gold_value or not values:
        return False
    try:
        return abs(float(gold_value) - float(values[-1])) < 1e-6
    except ValueError:
        return False


def math_boxed_match(gold: str, prediction: str) -> bool:
    def extract(value: str) -> str:
        boxed = re.findall(r"\\boxed\{([^{}]+)\}", value)
        if boxed:
            return boxed[-1].replace(" ", "").rstrip(".")
        numbers = re.findall(r"-?\d+(?:\.\d+)?", value)
        return (numbers[-1] if numbers else value).replace(" ", "").rstrip(".")

    gold_value = extract(gold)
    prediction_value = extract(prediction)
    if gold_value == prediction_value:
        return True
    try:
        return abs(float(gold_value) - float(prediction_value)) < 1e-6
    except ValueError:
        return False


def open_text_match(gold: str, prediction: str) -> bool:
    stop_words = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "as", "at", "by", "with", "from", "this", "that", "it", "its"}
    tokenize = lambda value: {word for word in re.findall(r"\w+", value.lower()) if len(word) > 1 and word not in stop_words}
    gold_tokens = tokenize(gold)
    prediction_tokens = tokenize(prediction)
    return bool(gold_tokens and len(gold_tokens & prediction_tokens) / len(gold_tokens) >= 0.5)


EVALUATORS = {
    "mmlu_match": mmlu_match,
    "gsm8k_numeric": gsm8k_numeric,
    "math_boxed_match": math_boxed_match,
    "open_text_match": open_text_match,
}


def evaluate_task(task: dict, prediction: str) -> bool | None:
    gold = task.get("gold_answer")
    if gold is None:
        return None
    evaluator = EVALUATORS.get(task.get("eval_fn", "open_text_match"), open_text_match)
    return evaluator(str(gold), str(prediction))
