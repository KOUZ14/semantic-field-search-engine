"""Evaluation framework for the query understanding model.

The evaluator intentionally uses only plain Python and the project modules. It
does not depend on pytest, NumPy, pandas, scikit-learn, or any reporting
library. Run it with:

    python3 evaluation.py

It prints a clean report and writes the same text to evaluation_report.txt.
"""

from embeddings import TRAINING_SENTENCES, WordEmbeddingTable
from encoder import EncoderBlock
from output_heads import CATEGORIES, EncoderOutputHeads
from tokenizer import SearchTokenizer


EVALUATION_QUERIES = [
    {
        "query": "best running shoe under $80",
        "expected": {
            "category": "footwear",
            "product_type": "running shoe",
            "price_min": None,
            "price_max": 80.0,
            "quality": ["best"],
            "negations": [],
        },
    },
    {
        "query": "cheap laptop that actually lasts",
        "expected": {
            "category": "electronics",
            "product_type": "laptop",
            "price_min": None,
            "price_max": None,
            "quality": ["long_lasting"],
            "negations": [],
        },
    },
    {
        "query": "comfortable office chair under $150",
        "expected": {
            "category": "other",
            "product_type": "office chair",
            "price_min": None,
            "price_max": 150.0,
            "quality": ["comfortable"],
            "negations": [],
        },
    },
    {
        "query": "wireless earbuds around $50",
        "expected": {
            "category": "electronics",
            "product_type": "earbuds",
            "price_min": 50.0,
            "price_max": 50.0,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "durable backpack for college",
        "expected": {
            "category": "accessories",
            "product_type": "backpack",
            "price_min": None,
            "price_max": None,
            "quality": ["durable"],
            "negations": [],
        },
    },
    {
        "query": "waterproof phone case for iphone",
        "expected": {
            "category": "accessories",
            "product_type": "phone case",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "warm winter jacket under $100",
        "expected": {
            "category": "clothing",
            "product_type": "jacket",
            "price_min": None,
            "price_max": 100.0,
            "quality": ["warm"],
            "negations": [],
        },
    },
    {
        "query": "lightweight travel stroller",
        "expected": {
            "category": "other",
            "product_type": "stroller",
            "price_min": None,
            "price_max": None,
            "quality": ["lightweight"],
            "negations": [],
        },
    },
    {
        "query": "quiet mechanical keyboard",
        "expected": {
            "category": "electronics",
            "product_type": "keyboard",
            "price_min": None,
            "price_max": None,
            "quality": ["quiet"],
            "negations": [],
        },
    },
    {
        "query": "fast phone charger",
        "expected": {
            "category": "electronics",
            "product_type": "phone charger",
            "price_min": None,
            "price_max": None,
            "quality": ["fast"],
            "negations": [],
        },
    },
    {
        "query": "something cozy for winter",
        "expected": {
            "category": "clothing",
            "product_type": "winter clothing",
            "price_min": None,
            "price_max": None,
            "quality": ["warm", "comfortable"],
            "negations": [],
        },
    },
    {
        "query": "gift for someone who has everything",
        "expected": {
            "category": "other",
            "product_type": "gift",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "thing to help me sleep better",
        "expected": {
            "category": "other",
            "product_type": "sleep aid",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "outfit for a rainy commute",
        "expected": {
            "category": "clothing",
            "product_type": "rain clothing",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "easy dinner gadget for small kitchen",
        "expected": {
            "category": "other",
            "product_type": "kitchen gadget",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "headphones without noise cancellation",
        "expected": {
            "category": "electronics",
            "product_type": "headphones",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["noise cancellation"],
        },
    },
    {
        "query": "running shoes not too bulky",
        "expected": {
            "category": "footwear",
            "product_type": "running shoes",
            "price_min": None,
            "price_max": None,
            "quality": ["lightweight"],
            "negations": ["bulky"],
        },
    },
    {
        "query": "backpack no leather",
        "expected": {
            "category": "accessories",
            "product_type": "backpack",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["leather"],
        },
    },
    {
        "query": "jacket that is not waterproof",
        "expected": {
            "category": "clothing",
            "product_type": "jacket",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["waterproof"],
        },
    },
    {
        "query": "laptop without touchscreen",
        "expected": {
            "category": "electronics",
            "product_type": "laptop",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["touchscreen"],
        },
    },
    {
        "query": "shampoo no fragrance no sulfates",
        "expected": {
            "category": "other",
            "product_type": "shampoo",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["fragrance", "sulfates"],
        },
    },
    {
        "query": "camera bag without logos",
        "expected": {
            "category": "accessories",
            "product_type": "camera bag",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["logos"],
        },
    },
    {
        "query": "dress shoes not black",
        "expected": {
            "category": "footwear",
            "product_type": "dress shoes",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["black"],
        },
    },
    {
        "query": "tablet case that won't scratch screen",
        "expected": {
            "category": "accessories",
            "product_type": "tablet case",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["scratch screen"],
        },
    },
    {
        "query": "protein powder not chocolate",
        "expected": {
            "category": "other",
            "product_type": "protein powder",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["chocolate"],
        },
    },
    {
        "query": "lightweight hiking boot waterproof under $120",
        "expected": {
            "category": "footwear",
            "product_type": "hiking boot",
            "price_min": None,
            "price_max": 120.0,
            "quality": ["lightweight"],
            "negations": [],
        },
    },
    {
        "query": "women's trail-running shoes between $60 and $100",
        "expected": {
            "category": "footwear",
            "product_type": "trail-running shoes",
            "price_min": 60.0,
            "price_max": 100.0,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "noise cancelling headphones under $200 with long battery",
        "expected": {
            "category": "electronics",
            "product_type": "headphones",
            "price_min": None,
            "price_max": 200.0,
            "quality": ["long_lasting"],
            "negations": [],
        },
    },
    {
        "query": "water-resistant jacket at 20% off not bulky",
        "expected": {
            "category": "clothing",
            "product_type": "jacket",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["bulky"],
        },
    },
    {
        "query": "small laptop under $700 for video editing",
        "expected": {
            "category": "electronics",
            "product_type": "laptop",
            "price_min": None,
            "price_max": 700.0,
            "quality": ["fast"],
            "negations": [],
        },
    },
    {
        "query": "comfortable sandals for wide feet under $40",
        "expected": {
            "category": "footwear",
            "product_type": "sandals",
            "price_min": None,
            "price_max": 40.0,
            "quality": ["comfortable"],
            "negations": [],
        },
    },
    {
        "query": "durable phone case no clear plastic under $25",
        "expected": {
            "category": "accessories",
            "product_type": "phone case",
            "price_min": None,
            "price_max": 25.0,
            "quality": ["durable"],
            "negations": ["clear plastic"],
        },
    },
    {
        "query": "warm socks for skiing not wool",
        "expected": {
            "category": "clothing",
            "product_type": "socks",
            "price_min": None,
            "price_max": None,
            "quality": ["warm"],
            "negations": ["wool"],
        },
    },
    {
        "query": "backpack for laptop waterproof less than $90",
        "expected": {
            "category": "accessories",
            "product_type": "backpack",
            "price_min": None,
            "price_max": 90.0,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "camping tent for two people under $150 lightweight",
        "expected": {
            "category": "outdoor_gear",
            "product_type": "camping tent",
            "price_min": None,
            "price_max": 150.0,
            "quality": ["lightweight"],
            "negations": [],
        },
    },
    {
        "query": "minimalist watch around $100 no leather strap",
        "expected": {
            "category": "accessories",
            "product_type": "watch",
            "price_min": 100.0,
            "price_max": 100.0,
            "quality": [],
            "negations": ["leather strap"],
        },
    },
    {
        "query": "kids tablet durable under $120 without ads",
        "expected": {
            "category": "electronics",
            "product_type": "tablet",
            "price_min": None,
            "price_max": 120.0,
            "quality": ["durable"],
            "negations": ["ads"],
        },
    },
    {
        "query": "running belt for phone keys no bounce",
        "expected": {
            "category": "accessories",
            "product_type": "running belt",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["bounce"],
        },
    },
    {
        "query": "blender strong enough for ice under $60",
        "expected": {
            "category": "other",
            "product_type": "blender",
            "price_min": None,
            "price_max": 60.0,
            "quality": ["durable"],
            "negations": [],
        },
    },
    {
        "query": "desk lamp with usb c under $35 not too bright",
        "expected": {
            "category": "other",
            "product_type": "desk lamp",
            "price_min": None,
            "price_max": 35.0,
            "quality": [],
            "negations": ["bright"],
        },
    },
    {
        "query": "best value air purifier for allergies",
        "expected": {
            "category": "other",
            "product_type": "air purifier",
            "price_min": None,
            "price_max": None,
            "quality": ["best"],
            "negations": [],
        },
    },
    {
        "query": "anniversary gift for husband who has everything",
        "expected": {
            "category": "other",
            "product_type": "gift",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "replacement for discontinued running shoe",
        "expected": {
            "category": "footwear",
            "product_type": "running shoe",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "jeans like levis 501 but stretchy",
        "expected": {
            "category": "clothing",
            "product_type": "jeans",
            "price_min": None,
            "price_max": None,
            "quality": ["comfortable"],
            "negations": [],
        },
    },
    {
        "query": "phone for senior parent easy to use",
        "expected": {
            "category": "electronics",
            "product_type": "phone",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "shoe that won't slip on restaurant floors",
        "expected": {
            "category": "footwear",
            "product_type": "shoe",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["slip"],
        },
    },
    {
        "query": "present for 10 year old who hates screens",
        "expected": {
            "category": "other",
            "product_type": "gift",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["screens"],
        },
    },
    {
        "query": "work bag that looks professional but fits gym clothes",
        "expected": {
            "category": "accessories",
            "product_type": "work bag",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": [],
        },
    },
    {
        "query": "hiking pants for hot weather no zip off legs",
        "expected": {
            "category": "clothing",
            "product_type": "hiking pants",
            "price_min": None,
            "price_max": None,
            "quality": [],
            "negations": ["zip off legs"],
        },
    },
    {
        "query": "cheap headphones that do not leak sound",
        "expected": {
            "category": "electronics",
            "product_type": "headphones",
            "price_min": None,
            "price_max": None,
            "quality": ["quiet"],
            "negations": ["leak sound"],
        },
    },
]


def argmax(probabilities):
    best_label = None
    best_score = None

    for label, score in probabilities.items():
        if best_score is None or score > best_score:
            best_label = label
            best_score = score

    return best_label


def build_model():
    tokenizer = SearchTokenizer()
    tokenizer.build_vocabulary(TRAINING_SENTENCES)
    embedding_table = WordEmbeddingTable(tokenizer.token_to_id, seed=7)
    encoder = EncoderBlock(embedding_table)
    heads = EncoderOutputHeads(encoder.embedding_dimension)

    return tokenizer, encoder, heads


def predict(query, tokenizer, encoder, heads):
    tokens = tokenizer.tokenize(query)
    token_ids = tokenizer.encode(query)
    trace = encoder.encode(token_ids)
    raw_output = heads.forward(trace["query_vector"], query, tokens)

    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "unknown_token_count": count_unknown_tokens(token_ids),
        "raw": raw_output,
        "category": argmax(raw_output["category"]),
        "price": raw_output["constraint"]["extraction"],
        "quality": raw_output["quality"]["signals_present"],
        "negations": [item["term"] for item in raw_output["negation"]["terms"]],
    }


def count_unknown_tokens(token_ids):
    count = 0

    for token_id in token_ids:
        if token_id == 0:
            count = count + 1

    return count


def price_score(expected, prediction):
    predicted_price = prediction["price"]
    expected_min = expected["price_min"]
    expected_max = expected["price_max"]

    if expected_min is None and expected_max is None:
        if predicted_price is None:
            return 1.0
        return 0.0

    if predicted_price is None:
        return 0.0

    field_scores = []

    if expected_min is not None:
        field_scores.append(float(predicted_price.get("price_min") == expected_min))

    if expected_max is not None:
        field_scores.append(float(predicted_price.get("price_max") == expected_max))

    if not field_scores:
        return 1.0

    return sum(field_scores) / len(field_scores)


def set_recall(expected_items, predicted_items):
    if not expected_items:
        return 1.0

    matched = 0

    for expected_item in expected_items:
        if contains_equivalent_term(expected_item, predicted_items):
            matched = matched + 1

    return matched / len(expected_items)


def contains_equivalent_term(expected_item, predicted_items):
    expected_words = expected_item.split()

    for predicted_item in predicted_items:
        if predicted_item == expected_item:
            return True

        predicted_words = predicted_item.split()

        if len(predicted_words) == 1 and predicted_item in expected_words:
            return True

    return False


def constraint_score(expected, prediction):
    price = price_score(expected, prediction)
    quality = set_recall(expected["quality"], prediction["quality"])

    return (price + quality) / 2.0


def overall_intent_score(expected, prediction):
    category = float(expected["category"] == prediction["category"])
    constraints = constraint_score(expected, prediction)
    negations = set_recall(expected["negations"], prediction["negations"])

    return (0.40 * category) + (0.35 * constraints) + (0.25 * negations)


def build_confusion_matrix(results):
    matrix = {}

    for expected_category in CATEGORIES:
        matrix[expected_category] = {}
        for predicted_category in CATEGORIES:
            matrix[expected_category][predicted_category] = 0

    for result in results:
        expected_category = result["expected"]["category"]
        predicted_category = result["prediction"]["category"]
        matrix[expected_category][predicted_category] = (
            matrix[expected_category][predicted_category] + 1
        )

    return matrix


def evaluate():
    tokenizer, encoder, heads = build_model()
    results = []

    for case in EVALUATION_QUERIES:
        prediction = predict(case["query"], tokenizer, encoder, heads)
        expected = case["expected"]

        result = {
            "query": case["query"],
            "expected": expected,
            "prediction": prediction,
            "category_correct": expected["category"] == prediction["category"],
            "constraint_score": constraint_score(expected, prediction),
            "negation_recall": set_recall(
                expected["negations"],
                prediction["negations"],
            ),
            "overall_intent_score": overall_intent_score(expected, prediction),
        }
        results.append(result)

    return results


def average(values):
    if not values:
        return 0.0

    return sum(values) / len(values)


def format_percent(value):
    return f"{value * 100:.1f}%"


def format_price(price):
    if price is None:
        return "none"

    parts = []

    if "price_min" in price:
        parts.append(f"min={price['price_min']}")

    if "price_max" in price:
        parts.append(f"max={price['price_max']}")

    if "around" in price:
        parts.append(f"around={price['around']}")

    return ", ".join(parts)


def format_list(items):
    if not items:
        return "none"

    return ", ".join(items)


def render_report(results):
    total = len(results)
    category_accuracy = average(
        [float(result["category_correct"]) for result in results]
    )
    constraint_accuracy = average(
        [result["constraint_score"] for result in results]
    )
    negation_recall = average([result["negation_recall"] for result in results])
    overall_intent = average(
        [result["overall_intent_score"] for result in results]
    )
    matrix = build_confusion_matrix(results)
    worst_results = sorted(
        results,
        key=lambda result: (
            result["overall_intent_score"],
            result["constraint_score"],
            result["negation_recall"],
        ),
    )[:10]

    lines = []
    lines.append("Query Understanding Evaluation Report")
    lines.append("=" * 42)
    lines.append("")
    lines.append(f"Evaluation cases: {total}")
    lines.append("Model under test: tokenizer -> random embeddings -> attention encoder -> output heads")
    lines.append("Dependency policy: standard-library Python only; no external metrics libraries")
    lines.append("")
    lines.append("Metric Summary")
    lines.append("-" * 14)
    lines.append(f"Category accuracy: {format_percent(category_accuracy)}")
    lines.append(f"Constraint extraction accuracy: {format_percent(constraint_accuracy)}")
    lines.append(f"Negation recall: {format_percent(negation_recall)}")
    lines.append(f"Overall intent match score: {format_percent(overall_intent)}")
    lines.append("")
    lines.append("Correct Output Specification")
    lines.append("-" * 28)

    for index, result in enumerate(results, start=1):
        expected = result["expected"]
        lines.append(
            f"{index:02d}. {result['query']} -> "
            f"category={expected['category']}; "
            f"product_type={expected['product_type']}; "
            f"price_min={expected['price_min']}; "
            f"price_max={expected['price_max']}; "
            f"quality={format_list(expected['quality'])}; "
            f"negations={format_list(expected['negations'])}"
        )

    lines.append("")
    lines.append("Category Confusion Matrix")
    lines.append("-" * 25)
    lines.append("Rows are expected categories. Columns are predicted categories.")
    header = "expected \\ predicted".ljust(22)
    for category in CATEGORIES:
        header = header + category[:12].rjust(14)
    lines.append(header)

    for expected_category in CATEGORIES:
        row = expected_category.ljust(22)
        for predicted_category in CATEGORIES:
            row = row + str(matrix[expected_category][predicted_category]).rjust(14)
        lines.append(row)

    lines.append("")
    lines.append("Worst Intent Matches")
    lines.append("-" * 20)

    for result in worst_results:
        prediction = result["prediction"]
        expected = result["expected"]
        lines.append(f"Query: {result['query']}")
        lines.append(
            "  expected: "
            f"category={expected['category']}, "
            f"price=({expected['price_min']}, {expected['price_max']}), "
            f"quality={format_list(expected['quality'])}, "
            f"negations={format_list(expected['negations'])}"
        )
        lines.append(
            "  predicted: "
            f"category={prediction['category']}, "
            f"price={format_price(prediction['price'])}, "
            f"quality={format_list(prediction['quality'])}, "
            f"negations={format_list(prediction['negations'])}, "
            f"unknown_tokens={prediction['unknown_token_count']}/{len(prediction['token_ids'])}"
        )
        lines.append(
            "  scores: "
            f"constraints={format_percent(result['constraint_score'])}, "
            f"negation_recall={format_percent(result['negation_recall'])}, "
            f"overall={format_percent(result['overall_intent_score'])}"
        )
        lines.append(f"  why: {explain_error(result)}")

    lines.append("")
    lines.append("Architecture-Level Error Analysis")
    lines.append("-" * 33)
    lines.append(
        "- Category errors dominate because the category head is an untrained "
        "softmax over random encoder features. There is no supervised signal "
        "that teaches 'shoe' -> footwear or 'laptop' -> electronics."
    )
    lines.append(
        "- The vocabulary is built from five demo training sentences. Most real "
        "query words become <UNK>, so many different searches collapse toward "
        "similar token ID sequences before attention runs."
    )
    lines.append(
        "- Price extraction works best because it bypasses the neural path and "
        "uses explicit regex decoders over the raw query."
    )
    lines.append(
        "- Negation extraction catches one token after markers such as 'not', "
        "'no', and 'without'. It misses multi-word negations such as 'noise "
        "cancellation', 'clear plastic', and 'leak sound' because there is no "
        "span model."
    )
    lines.append(
        "- Quality extraction is keyword-only. It finds exact learned words such "
        "as 'best', 'warm', 'durable', and 'lightweight', but it cannot infer "
        "semantic equivalents such as 'cozy' -> warm or 'video editing' -> fast."
    )

    return "\n".join(lines)


def explain_error(result):
    prediction = result["prediction"]
    expected = result["expected"]
    reasons = []

    if expected["category"] != prediction["category"]:
        reasons.append(
            "category came from random weights rather than learned product taxonomy"
        )

    if prediction["unknown_token_count"] > 0:
        reasons.append(
            "many important words were encoded as <UNK> because the vocabulary is tiny"
        )

    if result["constraint_score"] < 1.0:
        reasons.append(
            "the current constraint decoder only handles prices and exact quality keywords"
        )

    if result["negation_recall"] < 1.0:
        reasons.append(
            "negation decoder keeps only the first lookahead token instead of a full phrase"
        )

    if not reasons:
        reasons.append("the predicted structure matched the benchmark expectations")

    return "; ".join(reasons) + "."


def main():
    results = evaluate()
    report = render_report(results)

    print(report)

    with open("evaluation_report.txt", "w", encoding="utf-8") as report_file:
        report_file.write(report)
        report_file.write("\n")


if __name__ == "__main__":
    main()
