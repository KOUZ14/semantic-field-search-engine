"""Optimize per-label thresholds for quality and negation sigmoid heads.

Run:

    python3 model/threshold_optimizer.py

Optional arguments:

    python3 model/threshold_optimizer.py data/best_weights_v2.json

The script uses only the Python standard library and project modules. It
calibrates each label independently on data/validation_queries.json and writes
data/label_thresholds.json.
"""

import json
import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.trainer import Trainer, TrainableQueryModel


DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_WEIGHTS_PATH = os.path.join(DATA_DIR, "best_weights.json")
VALIDATION_PATH = os.path.join(DATA_DIR, "validation_queries.json")
THRESHOLDS_PATH = os.path.join(DATA_DIR, "label_thresholds.json")
THRESHOLD_CANDIDATES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GLOBAL_THRESHOLD = 0.5


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
        file.write("\n")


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
    mismatches = []

    for name in sorted(expected):
        expected_shape = shape_of(expected[name])
        actual_shape = shape_of(state.get(name))
        if expected_shape != actual_shape:
            mismatches.append((name, expected_shape, actual_shape))

    for name in sorted(set(state) - set(expected)):
        mismatches.append((name, None, shape_of(state[name])))

    return mismatches


def load_trained_model(weights_path):
    payload = load_json(weights_path)
    state = payload["weights"]
    trainer = Trainer()

    trainer.categories = list(payload["categories"])
    trainer.quality_vocabulary = list(payload["quality_vocabulary"])
    trainer.negation_vocabulary = list(payload["negation_vocabulary"])
    trainer.category_token_prior = payload.get("category_token_prior")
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

    mismatches = verify_weight_shapes(trainer.model, state)
    if mismatches:
        lines = []
        for name, expected_shape, actual_shape in mismatches:
            lines.append(
                f"{name}: expected {expected_shape}, loaded {actual_shape}"
            )
        detail = "\n".join(lines)
        raise RuntimeError(f"saved weights do not match model shape:\n{detail}")

    trainer.model.load_state_dict(state)
    trainer.model.category_token_prior = trainer.category_token_prior
    return trainer, payload


def normalize_label(label):
    return str(label or "").replace("_", " ").lower()


def expected_set(example, field_name):
    return set(normalize_label(label) for label in example.get(field_name) or [])


def collect_validation_scores(trainer, validation_examples):
    rows = []

    for example in validation_examples:
        token_ids = trainer.tokenizer.encode(example["query"])
        prediction = trainer.model.forward(token_ids)
        rows.append(
            {
                "query": example["query"],
                "quality_expected": expected_set(example, "quality_signals"),
                "negation_expected": expected_set(example, "negations"),
                "quality_scores": prediction["quality_probabilities"],
                "negation_scores": prediction["negation_probabilities"],
            }
        )

    return rows


def confusion_for_label(rows, labels, scores_name, expected_name, label_index, threshold):
    label = normalize_label(labels[label_index])
    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    for row in rows:
        actual_positive = label in row[expected_name]
        predicted_positive = row[scores_name][label_index] >= threshold

        if actual_positive and predicted_positive:
            true_positive = true_positive + 1
        elif not actual_positive and predicted_positive:
            false_positive = false_positive + 1
        elif actual_positive and not predicted_positive:
            false_negative = false_negative + 1
        else:
            true_negative = true_negative + 1

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def f1_from_confusion(confusion):
    true_positive = confusion["true_positive"]
    false_positive = confusion["false_positive"]
    false_negative = confusion["false_negative"]

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    if precision_denominator == 0:
        precision = 0.0
    else:
        precision = true_positive / precision_denominator
    if recall_denominator == 0:
        recall = 0.0
    else:
        recall = true_positive / recall_denominator

    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * (precision * recall) / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def metrics_for_label(rows, labels, scores_name, expected_name, label_index, threshold):
    confusion = confusion_for_label(
        rows,
        labels,
        scores_name,
        expected_name,
        label_index,
        threshold,
    )
    metrics = f1_from_confusion(confusion)
    metrics.update(confusion)
    return metrics


def better_candidate(candidate, best):
    if best is None:
        return True
    candidate_tuple = (
        candidate["f1"],
        candidate["precision"],
        candidate["recall"],
        candidate["threshold"],
    )
    best_tuple = (
        best["f1"],
        best["precision"],
        best["recall"],
        best["threshold"],
    )
    return candidate_tuple > best_tuple


def optimize_thresholds_for_head(rows, labels, scores_name, expected_name):
    thresholds = {}
    per_label = {}

    for label_index, label in enumerate(labels):
        best = None
        for threshold in THRESHOLD_CANDIDATES:
            candidate = metrics_for_label(
                rows,
                labels,
                scores_name,
                expected_name,
                label_index,
                threshold,
            )
            candidate["threshold"] = threshold
            if better_candidate(candidate, best):
                best = candidate

        thresholds[label] = best["threshold"]
        per_label[label] = best

    return thresholds, per_label


def evaluate_head(rows, labels, scores_name, expected_name, thresholds):
    per_label = {}
    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    for label_index, label in enumerate(labels):
        threshold = thresholds[label]
        metrics = metrics_for_label(
            rows,
            labels,
            scores_name,
            expected_name,
            label_index,
            threshold,
        )
        metrics["threshold"] = threshold
        per_label[label] = metrics
        true_positive = true_positive + metrics["true_positive"]
        false_positive = false_positive + metrics["false_positive"]
        false_negative = false_negative + metrics["false_negative"]
        true_negative = true_negative + metrics["true_negative"]

    micro = f1_from_confusion(
        {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        }
    )
    macro_f1 = average([per_label[label]["f1"] for label in labels])

    return {
        "micro": micro,
        "macro_f1": macro_f1,
        "per_label": per_label,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def average(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def constant_thresholds(labels, threshold):
    return {label: threshold for label in labels}


def format_percent(value):
    return f"{value * 100.0:.1f}%"


def weak_labels(per_label, maximum_f1=0.5):
    output = []
    for label, metrics in per_label.items():
        if metrics["f1"] < maximum_f1:
            output.append((label, metrics))
    output.sort(key=lambda item: (item[1]["f1"], item[1]["true_positive"], item[0]))
    return output


def lowest_labels(per_label, limit=10):
    rows = list(per_label.items())
    rows.sort(key=lambda item: (item[1]["f1"], item[1]["true_positive"], item[0]))
    return rows[:limit]


def print_head_report(name, global_report, optimized_report):
    print()
    print(f"{name.title()} head")
    print("-" * (len(name) + 5))
    print(
        "Global threshold: "
        f"micro F1={format_percent(global_report['micro']['f1'])}, "
        f"macro F1={format_percent(global_report['macro_f1'])}"
    )
    print(
        "Per-label thresholds: "
        f"micro F1={format_percent(optimized_report['micro']['f1'])}, "
        f"macro F1={format_percent(optimized_report['macro_f1'])}"
    )

    weak = weak_labels(optimized_report["per_label"])
    print(f"Labels with F1 < 0.5: {len(weak)}")
    print("10 lowest-F1 labels:")
    for label, metrics in lowest_labels(optimized_report["per_label"]):
        print(
            f"  {label}: "
            f"F1={metrics['f1']:.3f}, "
            f"P={metrics['precision']:.3f}, "
            f"R={metrics['recall']:.3f}, "
            f"threshold={metrics['threshold']:.1f}, "
            f"TP={metrics['true_positive']}, "
            f"FP={metrics['false_positive']}, "
            f"FN={metrics['false_negative']}"
        )


def print_per_label_scores(name, per_label):
    print()
    print(f"{name.title()} per-label F1 scores")
    print("-" * (len(name) + 20))
    rows = list(per_label.items())
    rows.sort(key=lambda item: item[0])
    for label, metrics in rows:
        print(
            f"{label}: "
            f"F1={metrics['f1']:.3f}, "
            f"P={metrics['precision']:.3f}, "
            f"R={metrics['recall']:.3f}, "
            f"threshold={metrics['threshold']:.1f}"
        )


def optimize(weights_path):
    trainer, payload = load_trained_model(weights_path)
    validation_examples = load_json(VALIDATION_PATH)
    rows = collect_validation_scores(trainer, validation_examples)

    quality_thresholds, optimized_quality_training_metrics = optimize_thresholds_for_head(
        rows,
        trainer.quality_vocabulary,
        "quality_scores",
        "quality_expected",
    )
    negation_thresholds, optimized_negation_training_metrics = optimize_thresholds_for_head(
        rows,
        trainer.negation_vocabulary,
        "negation_scores",
        "negation_expected",
    )

    thresholds_payload = {
        "quality": quality_thresholds,
        "negation": negation_thresholds,
    }
    save_json(THRESHOLDS_PATH, thresholds_payload)

    global_quality_report = evaluate_head(
        rows,
        trainer.quality_vocabulary,
        "quality_scores",
        "quality_expected",
        constant_thresholds(trainer.quality_vocabulary, GLOBAL_THRESHOLD),
    )
    global_negation_report = evaluate_head(
        rows,
        trainer.negation_vocabulary,
        "negation_scores",
        "negation_expected",
        constant_thresholds(trainer.negation_vocabulary, GLOBAL_THRESHOLD),
    )
    optimized_quality_report = evaluate_head(
        rows,
        trainer.quality_vocabulary,
        "quality_scores",
        "quality_expected",
        quality_thresholds,
    )
    optimized_negation_report = evaluate_head(
        rows,
        trainer.negation_vocabulary,
        "negation_scores",
        "negation_expected",
        negation_thresholds,
    )

    # Keep the optimizing pass observable if evaluation is changed later.
    optimized_quality_report["per_label"] = optimized_quality_training_metrics
    optimized_negation_report["per_label"] = optimized_negation_training_metrics

    print("Threshold optimization")
    print("======================")
    print(f"Weights: {weights_path}")
    print(f"Best epoch: {payload.get('best_epoch')}")
    print(f"Validation examples: {len(validation_examples)}")
    print(f"Quality labels: {len(trainer.quality_vocabulary)}")
    print(f"Negation labels: {len(trainer.negation_vocabulary)}")
    print(f"Saved thresholds: {THRESHOLDS_PATH}")

    print_head_report("quality", global_quality_report, optimized_quality_report)
    print_head_report("negation", global_negation_report, optimized_negation_report)
    print_per_label_scores("quality", optimized_quality_report["per_label"])
    print_per_label_scores("negation", optimized_negation_report["per_label"])


def main():
    weights_path = DEFAULT_WEIGHTS_PATH
    if len(sys.argv) > 1:
        weights_path = sys.argv[1]
        if not os.path.isabs(weights_path):
            weights_path = os.path.join(PROJECT_ROOT, weights_path)

    optimize(weights_path)


if __name__ == "__main__":
    main()
