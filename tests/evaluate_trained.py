"""Evaluate saved trained weights against the original and validation sets.

Run:

    python3 tests/evaluate_trained.py

This script intentionally uses only the Python standard library and project
modules. It writes the full report to results/evaluation_after_head_rewrite.txt.
"""

import json
import math
import os
import re
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation import EVALUATION_QUERIES
from model.heads import DEFAULT_THRESHOLD
from model.output_heads import NegationSpanHead, QualityPresenceHead
from model.trainer import PRICE_NORMALIZER, Trainer, TrainableQueryModel, argmax


WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "data", "best_weights.json")
VALIDATION_PATH = os.path.join(PROJECT_ROOT, "data", "validation_queries.json")
REPORT_PATH = os.path.join(PROJECT_ROOT, "results", "evaluation_after_head_rewrite.txt")

BEFORE_REWRITE = {
    "category_benchmark": 0.500,
    "category_validation": 0.810,
    "constraints_benchmark": 0.820,
    "constraints_validation": 0.795,
    "negation_recall_benchmark": 0.660,
    "negation_fpr_benchmark": 0.318,
    "negation_recall_validation": 0.520,
    "negation_fpr_validation": 0.314,
    "intent_benchmark": 0.652,
    "intent_validation": 0.732,
}

TARGETS = {
    "negation_false_positive_rate": 0.100,
    "negation_recall": 0.850,
    "quality_average": 3.000,
    "intent_benchmark": 0.750,
}

NEGATION_DIAGNOSTICS = [
    "best running shoe under $80",
    "waterproof jacket without down",
    "laptop no subscription",
    "comfortable chair",
    "cheap headphones not bose",
]

QUALITY_DIAGNOSTICS = [
    "best running shoe under $80",
    "cheap laptop",
    "something warm",
    "durable waterproof hiking boot",
    "comfortable lightweight jacket",
]

QUALITY_THRESHOLD = DEFAULT_THRESHOLD
NEGATION_THRESHOLD = DEFAULT_THRESHOLD
THRESHOLD_CANDIDATES = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
PRICE_TOLERANCE = 10.0


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def shape_of(value):
    if not isinstance(value, list):
        return ()
    if not value:
        return (0,)
    if isinstance(value[0], list):
        return (len(value), len(value[0]))
    return (len(value),)


def verify_weight_shapes(model, state):
    expected = model.state_dict()
    lines = []
    ok = True

    for name in sorted(expected):
        expected_shape = shape_of(expected[name])
        actual_shape = shape_of(state.get(name))
        status = "OK" if expected_shape == actual_shape else "BAD"
        if status != "OK":
            ok = False
        lines.append(f"  {name}: expected {expected_shape}, loaded {actual_shape} [{status}]")

    extra = sorted(set(state) - set(expected))
    for name in extra:
        ok = False
        lines.append(f"  {name}: unexpected key with shape {shape_of(state[name])} [BAD]")

    return ok, lines


def build_trained_model():
    payload = load_json(WEIGHTS_PATH)
    state = payload["weights"]
    trainer = Trainer()

    shape_ok, shape_lines = verify_weight_shapes(trainer.model, state)
    if not shape_ok:
        trainer.categories = list(payload["categories"])
        trainer.quality_vocabulary = list(payload["quality_vocabulary"])
        trainer.negation_vocabulary = list(payload["negation_vocabulary"])
        trainer.category_token_prior = payload["category_token_prior"]
        trainer.model = TrainableQueryModel(
            trainer.embedding_matrix,
            len(trainer.categories),
            len(trainer.quality_vocabulary),
            len(trainer.negation_vocabulary),
            category_token_prior=trainer.category_token_prior,
            category_prior_scale=4.0,
            hidden_dimension=trainer.hidden_dimension,
            seed=trainer.seed + 1,
        )
        shape_ok, shape_lines = verify_weight_shapes(trainer.model, state)

    if not shape_ok:
        detail = "\n".join(shape_lines)
        raise RuntimeError(
            "saved weights do not match the model shape even after rebuilding "
            f"from checkpoint labels:\n{detail}"
        )

    trainer.categories = list(payload["categories"])
    trainer.quality_vocabulary = list(payload["quality_vocabulary"])
    trainer.negation_vocabulary = list(payload["negation_vocabulary"])
    trainer.category_token_prior = payload["category_token_prior"]
    trainer.model.category_token_prior = payload["category_token_prior"]
    trainer.model.load_state_dict(state)

    return trainer, payload, shape_lines


def format_percent(value):
    return f"{value * 100:.1f}%"


def average(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def extract_price_constraint(raw_query):
    text = raw_query.lower()

    between_match = re.search(
        r"\bbetween\s+\$?(\d+(?:\.\d+)?)\s*(?:-|to|and)\s*\$?(\d+(?:\.\d+)?)",
        text,
    )
    if between_match:
        return {
            "price_min": float(between_match.group(1)),
            "price_max": float(between_match.group(2)),
        }

    max_match = re.search(
        r"\b(?:under|less than|below|max|maximum)\s+\$?(\d+(?:\.\d+)?)",
        text,
    )
    if max_match:
        return {"price_min": None, "price_max": float(max_match.group(1))}

    around_match = re.search(
        r"\b(?:around|about|approximately|roughly|maybe)\s+\$?(\d+(?:\.\d+)?)",
        text,
    )
    if around_match:
        price = float(around_match.group(1))
        return {"price_min": price, "price_max": price, "around": price}

    min_match = re.search(
        r"\b(?:over|more than|at least|min|minimum)\s+\$?(\d+(?:\.\d+)?)",
        text,
    )
    if min_match:
        return {"price_min": float(min_match.group(1)), "price_max": None}

    loose_dollar = re.search(r"\$(\d+(?:\.\d+)?)", text)
    if loose_dollar:
        return {"price_min": None, "price_max": float(loose_dollar.group(1))}

    return None


def predict(
    query,
    trainer,
    quality_threshold=QUALITY_THRESHOLD,
    negation_threshold=NEGATION_THRESHOLD,
):
    token_ids = trainer.tokenizer.encode(query)
    tokens = trainer.tokenizer.tokenize(query)
    cache = trainer.model.forward(token_ids)

    category_index = argmax(cache["category_probabilities"])
    quality_head = QualityPresenceHead(
        trainer.quality_vocabulary,
        tokenizer=trainer.tokenizer,
    )
    negation_head = NegationSpanHead(
        trainer.negation_vocabulary,
        tokenizer=trainer.tokenizer,
    )
    quality = quality_head.predict(tokens)
    negations = negation_head.predict(tokens)

    model_price_max = cache["price_prediction"] * PRICE_NORMALIZER

    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "unknown_token_count": count_unknown_tokens(token_ids),
        "category": trainer.categories[category_index],
        "category_probabilities": {
            trainer.categories[index]: cache["category_probabilities"][index]
            for index in range(len(trainer.categories))
        },
        "price": extract_price_constraint(query),
        "model_price_max": model_price_max,
        "quality": quality,
        "quality_probabilities": {
            trainer.quality_vocabulary[index]: cache["quality_probabilities"][index]
            for index in range(len(trainer.quality_vocabulary))
        },
        "negations": negations,
        "negation_probabilities": {
            trainer.negation_vocabulary[index]: cache["negation_probabilities"][index]
            for index in range(len(trainer.negation_vocabulary))
        },
        "attention_entropy": average_attention_entropy(cache["attention_weights"]),
    }


def count_unknown_tokens(token_ids):
    count = 0
    for token_id in token_ids:
        if token_id == 0:
            count = count + 1
    return count


def average_attention_entropy(attention_weights):
    entropies = []
    for row in attention_weights:
        total = 0.0
        for value in row:
            if value > 0.0:
                total = total - value * math.log(value)
        if row:
            total = total / math.log(len(row))
        entropies.append(total)
    return average(entropies)


def price_score(expected, prediction):
    predicted_price = prediction["price"]
    expected_min = expected.get("price_min")
    expected_max = expected.get("price_max")

    if expected_min is None and expected_max is None:
        return 1.0 if predicted_price is None else 0.0

    if predicted_price is None:
        return 0.0

    field_scores = []
    if expected_min is not None:
        field_scores.append(float(numbers_match(predicted_price.get("price_min"), expected_min)))
    if expected_max is not None:
        field_scores.append(float(numbers_match(predicted_price.get("price_max"), expected_max)))

    if not field_scores:
        return 1.0
    return sum(field_scores) / len(field_scores)


def numbers_match(left, right):
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= PRICE_TOLERANCE


def contains_equivalent_term(expected_item, predicted_items):
    expected_item = expected_item.replace("_", " ").lower()
    expected_words = expected_item.split()

    for predicted_item in predicted_items:
        predicted_item = predicted_item.replace("_", " ").lower()
        if predicted_item == expected_item:
            return True
        if len(predicted_item.split()) == 1 and predicted_item in expected_words:
            return True
        if len(expected_words) == 1 and expected_item in predicted_item.split():
            return True
    return False


def set_recall(expected_items, predicted_items):
    if not expected_items:
        return 1.0

    matched = 0
    for expected_item in expected_items:
        if contains_equivalent_term(expected_item, predicted_items):
            matched = matched + 1
    return matched / len(expected_items)


def constraint_score(expected, prediction):
    quality = expected.get("quality")
    if quality is None:
        quality = expected.get("quality_signals") or []
    return (price_score(expected, prediction) + set_recall(quality, prediction["quality"])) / 2.0


def negation_recall(expected, prediction):
    return set_recall(expected.get("negations") or [], prediction["negations"])


def overall_intent_score(expected, prediction):
    category = float(expected["category"] == prediction["category"])
    constraints = constraint_score(expected, prediction)
    negations = negation_recall(expected, prediction)
    return (0.40 * category) + (0.35 * constraints) + (0.25 * negations)


def normalize_original_case(case):
    return {
        "query": case["query"],
        "expected": case["expected"],
    }


def normalize_validation_case(item):
    return {
        "query": item["query"],
        "expected": {
            "category": item["category"],
            "price_min": item.get("price_min"),
            "price_max": item.get("price_max"),
            "quality": item.get("quality_signals") or [],
            "negations": item.get("negations") or [],
            "context": item.get("context"),
        },
    }


def evaluate_cases(
    cases,
    trainer,
    quality_threshold=QUALITY_THRESHOLD,
    negation_threshold=NEGATION_THRESHOLD,
):
    results = []
    for case in cases:
        prediction = predict(
            case["query"],
            trainer,
            quality_threshold=quality_threshold,
            negation_threshold=negation_threshold,
        )
        expected = case["expected"]
        result = {
            "query": case["query"],
            "expected": expected,
            "prediction": prediction,
            "category_correct": expected["category"] == prediction["category"],
            "constraint_score": constraint_score(expected, prediction),
            "negation_recall": negation_recall(expected, prediction),
            "overall_intent_score": overall_intent_score(expected, prediction),
        }
        results.append(result)
    return results


def normalized_label_set(items):
    return set((item or "").replace("_", " ").lower() for item in items)


def multilabel_confusion_metrics(results, label_vocabulary, field_name, prediction_name):
    labels = list(label_vocabulary)
    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    for result in results:
        expected = normalized_label_set(result["expected"].get(field_name) or [])
        predicted = normalized_label_set(result["prediction"].get(prediction_name) or [])
        for label in labels:
            normalized = label.replace("_", " ").lower()
            in_expected = normalized in expected
            in_predicted = normalized in predicted
            if in_expected and in_predicted:
                true_positive = true_positive + 1
            elif not in_expected and in_predicted:
                false_positive = false_positive + 1
            elif in_expected and not in_predicted:
                false_negative = false_negative + 1
            else:
                true_negative = true_negative + 1

    recall_denominator = true_positive + false_negative
    false_positive_denominator = false_positive + true_negative
    if recall_denominator == 0:
        recall = 1.0
    else:
        recall = true_positive / recall_denominator
    if false_positive_denominator == 0:
        false_positive_rate = 0.0
    else:
        false_positive_rate = false_positive / false_positive_denominator

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "recall": recall,
        "false_positive_rate": false_positive_rate,
        "score": recall - false_positive_rate,
    }


def find_optimal_negation_threshold(validation_cases, trainer):
    rows = []
    best = None
    for threshold in THRESHOLD_CANDIDATES:
        results = evaluate_cases(
            validation_cases,
            trainer,
            quality_threshold=QUALITY_THRESHOLD,
            negation_threshold=threshold,
        )
        metrics = multilabel_confusion_metrics(
            results,
            trainer.negation_vocabulary,
            "negations",
            "negations",
        )
        row = {
            "threshold": threshold,
            "recall": metrics["recall"],
            "false_positive_rate": metrics["false_positive_rate"],
            "score": metrics["score"],
        }
        rows.append(row)
        if best is None or row["score"] > best["score"]:
            best = row

    return best, rows


def summarize(results):
    return {
        "category_accuracy": average([float(item["category_correct"]) for item in results]),
        "constraint_accuracy": average([item["constraint_score"] for item in results]),
        "negation_recall": average([item["negation_recall"] for item in results]),
        "overall_intent": average([item["overall_intent_score"] for item in results]),
    }


def wrong_results(results):
    output = []
    for result in results:
        if (
            not result["category_correct"]
            or result["constraint_score"] < 1.0
            or result["negation_recall"] < 1.0
        ):
            output.append(result)
    return output


def expected_quality(expected):
    return expected.get("quality") if expected.get("quality") is not None else expected.get("quality_signals") or []


def format_list(items):
    if not items:
        return "none"
    return ", ".join(items)


def format_price(price):
    if price is None:
        return "none"
    parts = []
    for key in ["price_min", "price_max", "around"]:
        if key in price:
            parts.append(f"{key}={price[key]}")
    return ", ".join(parts)


def top_probabilities(probabilities, limit=5):
    pairs = [(score, label) for label, score in probabilities.items()]
    pairs.sort(reverse=True)
    return ", ".join(f"{label}={score:.3f}" for score, label in pairs[:limit])


def classify_failed_layer(result):
    expected = result["expected"]
    prediction = result["prediction"]
    token_count = len(prediction["token_ids"])
    unknown_ratio = 0.0
    if token_count:
        unknown_ratio = prediction["unknown_token_count"] / token_count

    if unknown_ratio >= 0.35:
        return "embedding"

    if expected["category"] != prediction["category"]:
        return "head"

    if set_recall(expected_quality(expected), prediction["quality"]) < 1.0:
        return "head"

    if negation_recall(expected, prediction) < 1.0:
        return "attention"

    if constraint_score(expected, prediction) < 1.0:
        return "head"

    return "head"


def suggest_fix(result):
    expected = result["expected"]
    prediction = result["prediction"]
    layer = classify_failed_layer(result)

    if layer == "embedding":
        return "Expand data/vocabulary.json with this query pattern so key product and modifier tokens stop collapsing to <UNK>."

    if expected["category"] != prediction["category"]:
        return f"Add hard negatives or more training examples that separate {expected['category']} from {prediction['category']} for these product words."

    if set_recall(expected_quality(expected), prediction["quality"]) < 1.0:
        missing = []
        for item in expected_quality(expected):
            if not contains_equivalent_term(item, prediction["quality"]):
                missing.append(item)
        return "Train the quality head on the missing signal(s): " + format_list(missing) + "."

    if negation_recall(expected, prediction) < 1.0:
        return "Add marker or vocabulary coverage for the missed negated span."

    return "Calibrate the relevant head threshold on validation data instead of using a fixed 0.50 cutoff."


def render_prediction(result):
    expected = result["expected"]
    prediction = result["prediction"]
    return [
        f"  predicted: category={prediction['category']}; price={format_price(prediction['price'])}; "
        f"quality={format_list(prediction['quality'])}; negations={format_list(prediction['negations'])}",
        f"  correct:   category={expected['category']}; price_min={expected.get('price_min')}; "
        f"price_max={expected.get('price_max')}; quality={format_list(expected_quality(expected))}; "
        f"negations={format_list(expected.get('negations') or [])}",
        f"  layer failed: {classify_failed_layer(result)}",
        f"  fix: {suggest_fix(result)}",
        f"  top categories: {top_probabilities(prediction['category_probabilities'], 3)}",
    ]


def per_category_accuracy(results):
    totals = {}
    correct = {}
    for result in results:
        category = result["expected"]["category"]
        totals[category] = totals.get(category, 0) + 1
        if result["category_correct"]:
            correct[category] = correct.get(category, 0) + 1
    output = {}
    for category in totals:
        output[category] = correct.get(category, 0) / totals[category]
    return output


def weakest_category_block(results):
    per_category = per_category_accuracy(results)
    weakest = sorted((score, category) for category, score in per_category.items())[0][1]
    category_results = [item for item in results if item["expected"]["category"] == weakest]
    category_results.sort(key=lambda item: item["overall_intent_score"])

    wrong = [item for item in category_results if not item["category_correct"]]
    unknown_average = average(
        [
            item["prediction"]["unknown_token_count"] / len(item["prediction"]["token_ids"])
            for item in category_results
            if item["prediction"]["token_ids"]
        ]
    )
    common_predictions = {}
    for item in wrong:
        predicted = item["prediction"]["category"]
        common_predictions[predicted] = common_predictions.get(predicted, 0) + 1
    confused_with = sorted((count, category) for category, count in common_predictions.items())
    if confused_with:
        confusion_text = ", ".join(f"{category} ({count})" for count, category in reversed(confused_with))
    else:
        confusion_text = "no category confusions"

    lines = []
    lines.append(f"Weakest category: {weakest} ({format_percent(per_category[weakest])})")
    lines.append("5 most wrong queries from that category:")
    for result in category_results[:5]:
        lines.append(f"- {result['query']} [{format_percent(result['overall_intent_score'])}]")
        lines.extend(render_prediction(result))
    lines.append(
        "Pattern: this category is hard because its examples share tokens and buying contexts "
        f"with other categories; wrong cases are mostly confused with {confusion_text}. "
        f"The average unknown-token ratio is {format_percent(unknown_average)}, so embedding "
        "coverage is also part of the failure when category-specific product words are missing."
    )
    return lines


def target_explanations(summary, dataset_name):
    lines = []
    for key, target in TARGETS.items():
        actual = summary[key]
        if actual >= target:
            continue
        if key == "category_accuracy":
            reason = "category routing is still weak; the saved checkpoint relies heavily on token priors and undertrained category weights."
            next_step = "continue training from this checkpoint with more category-balanced hard negatives and checkpoint on full intent, not category alone."
        elif key == "constraint_accuracy":
            reason = "quality extraction is now explicit-token gated, so it misses labels whose evidence is not covered by the lexicon."
            next_step = "expand the quality trigger lexicon with observed synonym phrases."
        elif key == "negation_recall":
            reason = "the marker/span decoder misses negations when the marker is absent from the tokenizer vocabulary or the span wording is outside the label vocabulary."
            next_step = "expand marker coverage and add canonical labels for common excluded spans."
        else:
            reason = "overall intent is pulled down by the failed category, quality, and negation components."
            next_step = "optimize against the same weighted intent score used by evaluation rather than validation loss alone."
        lines.append(
            f"{dataset_name} missed {key}: actual {format_percent(actual)} < target {format_percent(target)}. "
            f"Why: {reason} Next training step: {next_step}"
        )
    return lines


def render_threshold_table(rows):
    lines = []
    lines.append("threshold  recall  false_positive_rate  recall_minus_fpr")
    for row in rows:
        lines.append(
            f"{row['threshold']:.2f}".ljust(10)
            + f"{format_percent(row['recall']).rjust(7)}  "
            + f"{format_percent(row['false_positive_rate']).rjust(19)}  "
            + f"{row['score']:.3f}"
        )
    return lines


def result_negation_false_positives(result):
    expected = normalized_label_set(result["expected"].get("negations") or [])
    predicted = result["prediction"].get("negations") or []
    output = []
    for item in predicted:
        normalized = (item or "").replace("_", " ").lower()
        if normalized not in expected:
            output.append(item)
    return output


def render_negation_failures(results, heading):
    lines = [heading]
    for result in results:
        recall = negation_recall(result["expected"], result["prediction"])
        false_positives = result_negation_false_positives(result)
        if recall >= 1.0 and not false_positives:
            continue
        lines.append(f"- {result['query']}")
        lines.append(f"  expected negations: {result['expected'].get('negations') or []}")
        lines.append(f"  head output: {result['prediction']['negations']}")
    if len(lines) == 1:
        lines.append("- none")
    return lines


def target_failure_lines(
    original_results,
    validation_results,
    original_summary,
    original_negation_metrics,
    validation_negation_metrics,
    original_quality_average,
    validation_quality_average,
):
    lines = []

    if original_negation_metrics["false_positive_rate"] >= TARGETS["negation_false_positive_rate"]:
        lines.append(
            "Missed: benchmark negation false positive rate "
            f"{format_percent(original_negation_metrics['false_positive_rate'])} >= "
            f"{format_percent(TARGETS['negation_false_positive_rate'])}."
        )
        lines.extend(render_negation_failures(original_results, "Benchmark negation failure queries:"))

    if validation_negation_metrics["false_positive_rate"] >= TARGETS["negation_false_positive_rate"]:
        lines.append(
            "Missed: validation negation false positive rate "
            f"{format_percent(validation_negation_metrics['false_positive_rate'])} >= "
            f"{format_percent(TARGETS['negation_false_positive_rate'])}."
        )
        lines.extend(render_negation_failures(validation_results, "Validation negation failure queries:"))

    if original_negation_metrics["recall"] <= TARGETS["negation_recall"]:
        lines.append(
            "Missed: benchmark negation recall "
            f"{format_percent(original_negation_metrics['recall'])} <= "
            f"{format_percent(TARGETS['negation_recall'])}."
        )
        lines.extend(render_negation_failures(original_results, "Benchmark negation failure queries:"))

    if validation_negation_metrics["recall"] <= TARGETS["negation_recall"]:
        lines.append(
            "Missed: validation negation recall "
            f"{format_percent(validation_negation_metrics['recall'])} <= "
            f"{format_percent(TARGETS['negation_recall'])}."
        )
        lines.extend(render_negation_failures(validation_results, "Validation negation failure queries:"))

    if original_quality_average >= TARGETS["quality_average"]:
        lines.append(
            f"Missed: benchmark quality average {original_quality_average:.2f} >= "
            f"{TARGETS['quality_average']:.2f}."
        )
        for result in original_results:
            if len(result["prediction"]["quality"]) >= TARGETS["quality_average"]:
                lines.append(f"- {result['query']}")
                lines.append(f"  head output: {result['prediction']['quality']}")

    if validation_quality_average >= TARGETS["quality_average"]:
        lines.append(
            f"Missed: validation quality average {validation_quality_average:.2f} >= "
            f"{TARGETS['quality_average']:.2f}."
        )
        for result in validation_results:
            if len(result["prediction"]["quality"]) >= TARGETS["quality_average"]:
                lines.append(f"- {result['query']}")
                lines.append(f"  head output: {result['prediction']['quality']}")

    if original_summary["overall_intent"] <= TARGETS["intent_benchmark"]:
        lines.append(
            "Missed: benchmark intent match "
            f"{format_percent(original_summary['overall_intent'])} <= "
            f"{format_percent(TARGETS['intent_benchmark'])}."
        )
        for result in original_results:
            if result["overall_intent_score"] < TARGETS["intent_benchmark"]:
                lines.append(f"- {result['query']}")
                lines.append(
                    f"  head output: quality={result['prediction']['quality']}; "
                    f"negations={result['prediction']['negations']}; "
                    f"category={result['prediction']['category']}; "
                    f"price={result['prediction']['price']}"
                )

    if not lines:
        lines.append("All rewrite targets were met.")

    return lines


def render_report(
    trainer_for_report,
    payload,
    shape_lines,
    original_results,
    validation_results,
    optimal_negation_threshold,
    threshold_rows,
    original_negation_metrics,
    validation_negation_metrics,
):
    original_summary = summarize(original_results)
    validation_summary = summarize(validation_results)
    original_quality_average = average(
        [len(item["prediction"]["quality"]) for item in original_results]
    )
    validation_quality_average = average(
        [len(item["prediction"]["quality"]) for item in validation_results]
    )

    comparison_rows = [
        (
            "Category (benchmark)",
            BEFORE_REWRITE["category_benchmark"],
            original_summary["category_accuracy"],
        ),
        (
            "Category (validation)",
            BEFORE_REWRITE["category_validation"],
            validation_summary["category_accuracy"],
        ),
        (
            "Constraints (bench)",
            BEFORE_REWRITE["constraints_benchmark"],
            original_summary["constraint_accuracy"],
        ),
        (
            "Constraints (valid)",
            BEFORE_REWRITE["constraints_validation"],
            validation_summary["constraint_accuracy"],
        ),
        (
            "Negation recall (bench)",
            BEFORE_REWRITE["negation_recall_benchmark"],
            original_negation_metrics["recall"],
        ),
        (
            "Negation FPR (bench)",
            BEFORE_REWRITE["negation_fpr_benchmark"],
            original_negation_metrics["false_positive_rate"],
        ),
        (
            "Negation recall (valid)",
            BEFORE_REWRITE["negation_recall_validation"],
            validation_negation_metrics["recall"],
        ),
        (
            "Negation FPR (valid)",
            BEFORE_REWRITE["negation_fpr_validation"],
            validation_negation_metrics["false_positive_rate"],
        ),
        (
            "Intent match (bench)",
            BEFORE_REWRITE["intent_benchmark"],
            original_summary["overall_intent"],
        ),
        (
            "Intent match (valid)",
            BEFORE_REWRITE["intent_validation"],
            validation_summary["overall_intent"],
        ),
    ]

    lines = []
    lines.append("Evaluation After Head Rewrite")
    lines.append("=" * 29)
    lines.append("")
    lines.append(f"Weights: {WEIGHTS_PATH}")
    lines.append(f"Best epoch: {payload.get('best_epoch')}")
    lines.append(f"Best validation loss: {payload.get('best_validation_loss')}")
    lines.append("Weights shape check:")
    lines.extend(shape_lines)
    lines.append("Comparison")
    lines.append("-" * 10)
    lines.append(f"{'Metric'.ljust(27)} {'Before'.rjust(8)} {'After'.rjust(8)}")
    lines.append("-" * 45)
    for metric, before, after in comparison_rows:
        lines.append(
            f"{metric.ljust(27)} {format_percent(before).rjust(8)} {format_percent(after).rjust(8)}"
        )
    lines.append("")
    lines.append(f"Quality signals/query (bench): {original_quality_average:.2f}")
    lines.append(f"Quality signals/query (valid): {validation_quality_average:.2f}")
    lines.append("")
    lines.append("Negation Diagnostics")
    lines.append("-" * 20)
    for query in NEGATION_DIAGNOSTICS:
        prediction = predict(query, trainer_for_report)["negations"]
        lines.append(f"{query!r} -> {prediction}")
    lines.append("")
    lines.append("Quality Diagnostics")
    lines.append("-" * 19)
    for query in QUALITY_DIAGNOSTICS:
        prediction = predict(query, trainer_for_report)["quality"]
        lines.append(f"{query!r} -> {prediction}")
    lines.append("")
    lines.append("Target Check")
    lines.append("-" * 12)
    lines.extend(
        target_failure_lines(
            original_results,
            validation_results,
            original_summary,
            original_negation_metrics,
            validation_negation_metrics,
            original_quality_average,
            validation_quality_average,
        )
    )
    lines.append("")
    lines.append("Threshold Table")
    lines.append("-" * 15)
    lines.append(
        "Retained for comparability only; deterministic negation ignores this threshold."
    )
    lines.append(
        f"Reference threshold: {optimal_negation_threshold['threshold']:.2f} "
        f"(recall - false_positive_rate = {optimal_negation_threshold['score']:.3f})"
    )
    lines.extend(render_threshold_table(threshold_rows))
    return "\n".join(lines)


def main():
    trainer, payload, shape_lines = build_trained_model()
    original_cases = [normalize_original_case(item) for item in EVALUATION_QUERIES]
    validation_cases = [normalize_validation_case(item) for item in load_json(VALIDATION_PATH)]

    optimal_negation_threshold, threshold_rows = find_optimal_negation_threshold(
        validation_cases,
        trainer,
    )
    negation_threshold = optimal_negation_threshold["threshold"]

    original_results = evaluate_cases(
        original_cases,
        trainer,
        quality_threshold=QUALITY_THRESHOLD,
        negation_threshold=negation_threshold,
    )
    validation_results = evaluate_cases(
        validation_cases,
        trainer,
        quality_threshold=QUALITY_THRESHOLD,
        negation_threshold=negation_threshold,
    )
    original_negation_metrics = multilabel_confusion_metrics(
        original_results,
        trainer.negation_vocabulary,
        "negations",
        "negations",
    )
    validation_negation_metrics = multilabel_confusion_metrics(
        validation_results,
        trainer.negation_vocabulary,
        "negations",
        "negations",
    )
    report = render_report(
        trainer,
        payload,
        shape_lines,
        original_results,
        validation_results,
        optimal_negation_threshold,
        threshold_rows,
        original_negation_metrics,
        validation_negation_metrics,
    )

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(report)
        file.write("\n")

    print()
    print(f"Saved full report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
