"""Complete semantic field search engine pipeline.

This module wires the five engine components together:

1. QueryInjector
2. SemanticPotential
3. FieldSolver
4. FieldReadout
5. FieldVisualizer

It is intentionally plain Python and uses only the standard library plus local
project modules.
"""

import contextlib
import datetime
import io
import json
import os
import sys
import time


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.injector import QueryInjector
from engine.potential import SemanticPotential
from engine.readout import FieldReadout
from engine.solver import FieldSolver
from engine.space import SemanticSpace
from engine.visualizer import FieldVisualizer
from model.trainer import Trainer
from crawler.robots import RobotsParser
from crawler.fetcher import PageFetcher
from crawler.parser import ProductParser
from crawler.storage import ProductStorage
from crawler.crawler import VerticalCrawler


DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
VOCABULARY_PATH = os.path.join(DATA_DIR, "vocabulary.json")
BEST_WEIGHTS_PATH = os.path.join(DATA_DIR, "best_weights.json")
SEARCH_LOG_PATH = os.path.join(RESULTS_DIR, "search_log.json")

TEST_QUERIES = [
    "best running shoe for under $80",
    "something for running",
    "waterproof hiking boot without leather under $120",
    "athletic",
    "cheap laptop good battery not subscription",
]


def initialize_engine():
    """Load all engine components once and return them in a dictionary."""
    vocabulary = _load_json(VOCABULARY_PATH)
    weights = _load_json(BEST_WEIGHTS_PATH)

    model = Trainer(epochs=0)
    loaded_weights = model.load_existing_best_weights()
    weights_epoch = _loaded_epoch(loaded_weights or weights)

    space = SemanticSpace(resolution=40)
    potential = SemanticPotential(space, vocabulary)
    potential.build_wells()
    potential.compute_landscape()

    injector = QueryInjector(space, vocabulary, model)
    solver = FieldSolver(space, potential)
    readout = FieldReadout(space, potential)
    visualizer = FieldVisualizer(space, potential)
    robots = RobotsParser()
    fetcher = PageFetcher(robots)
    parser = ProductParser()
    storage = ProductStorage()

    components = {
        "vocabulary": vocabulary,
        "weights": weights,
        "model": model,
        "tokenizer": model.tokenizer,
        "encoder": model.model,
        "output_heads": {
            "categories": list(model.categories),
            "quality_vocabulary": list(model.quality_vocabulary),
            "negation_vocabulary": list(model.negation_vocabulary),
        },
        "space": space,
        "potential": potential,
        "injector": injector,
        "solver": solver,
        "readout": readout,
        "visualizer": visualizer,
        "robots": robots,
        "fetcher": fetcher,
        "parser": parser,
        "storage": storage,
    }

    print("Semantic space: {count} grid points".format(count=space.total_points))
    print("Vocabulary wells: {count} concepts loaded".format(count=len(potential.wells)))
    print("Model: loaded from epoch {epoch}".format(epoch=weights_epoch))
    print("Engine ready.")

    return components


def refresh_products(category, components, max_pages=50):
    """Crawl real product pages for category and print the crawl summary."""
    print("Starting refresh for category: {category}".format(category=category))
    crawler = VerticalCrawler(
        components["fetcher"],
        components["parser"],
        components["storage"],
        category,
    )
    summary = crawler.crawl(max_pages=max_pages)
    print("Crawl summary:")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def search(query_string, components, animate=False):
    """Run injection, solve, readout, formatting, and performance logging."""
    started = time.time()

    injector = components["injector"]
    solver = components["solver"]
    readout = components["readout"]
    visualizer = components["visualizer"]
    storage = components["storage"]

    injection = injector.inject(query_string)
    products = storage.export_for_engine(injection["parsed"])
    if not products:
        print("No products crawled yet for this category.")
        print("Run: refresh [category] to crawl products.")
        return None

    solver_phase = _calibrate_injection_phase(injection)
    print(
        "Phase: [{phase}] T={temperature:.2f}".format(
            phase=solver_phase.upper(),
            temperature=injection["temperature"],
        )
    )

    delta_t, epsilon, max_iterations = solver.get_phase_params(solver_phase)
    if animate:
        result = visualizer.animate(
            solver,
            injection["initial_field"],
            injection["diffusion"],
            solver_phase,
            query_string,
        )
    else:
        # The solver has diagnostic iteration prints; keep search output focused
        # on the public pipeline messages requested by the caller.
        with contextlib.redirect_stdout(io.StringIO()):
            result = solver.solve(
                injection["initial_field"],
                injection["diffusion"],
                max_iterations=max_iterations,
                epsilon=epsilon,
                delta_t=delta_t,
            )

    print("Converged in {iterations} iterations".format(
        iterations=result["iterations"],
    ))

    peaks = readout.find_peaks(result["field"])
    psi = readout.compute_psi(result["field"])
    raw_phase = readout.classify_result_phase(psi)
    ranked = readout.score_products(
        result["field"],
        products,
        injection["parsed"],
    )
    ranked = _calibrate_ranked_products(ranked, injection["parsed"])
    phase = _calibrate_result_phase(raw_phase, solver_phase, psi, injection["parsed"])

    output = readout.format_results(ranked, phase, peaks)
    elapsed_ms = (time.time() - started) * 1000.0

    response = {
        "query": query_string,
        "phase": phase,
        "psi": psi,
        "iterations": result["iterations"],
        "peaks": peaks,
        "results": ranked,
        "formatted": output,
    }
    _log_search(response, elapsed_ms)
    return response


def run_interactive(components):
    """Run a simple stdin/stdout search loop."""
    print("╔══════════════════════════════════════╗")
    print("║     SEMANTIC FIELD SEARCH ENGINE     ║")
    print("║     Pure Python — No Frameworks      ║")
    print("╚══════════════════════════════════════╝")

    while True:
        query = input("Query: ").strip()
        if query == "quit":
            break
        if query == "stats":
            print(json.dumps(components["storage"].stats(), indent=2, sort_keys=True))
            continue
        if query.startswith("refresh "):
            category = query.split("refresh ", 1)[1].strip()
            refresh_products(category, components)
            total = components["storage"].stats().get("total_products", 0)
            print(
                "Refreshed {category}. Products in storage: {count}".format(
                    category=category,
                    count=total,
                )
            )
            continue
        if not query:
            continue

        started = time.time()
        result = search(query, components)
        if result is None:
            continue
        elapsed_ms = (time.time() - started) * 1000.0
        print(result["formatted"])
        print("─" * 40)
        print("Resolved in {milliseconds:.0f}ms".format(milliseconds=elapsed_ms))


def run_test_searches(components):
    """Run the five required non-interactive test searches."""
    for query in TEST_QUERIES:
        print("=" * 72)
        print('Query: "{query}"'.format(query=query))
        result = search(query, components)
        if result is None:
            continue
        print("Phase: {phase} | Ψ={psi:.3f}".format(
            phase=result["phase"],
            psi=result["psi"],
        ))
        print("Iterations: {iterations}".format(iterations=result["iterations"]))
        print(result["formatted"])


def build_test_products(vocabulary):
    """Return the ten readout prompt products plus ten broader demo products."""
    return [
        _product(
            "Brooks Ghost 15",
            79.99,
            "footwear",
            ["running", "neutral", "cushioned"],
            vocabulary,
        ),
        _product(
            "Nike Air Zoom",
            110.00,
            "footwear",
            ["running", "responsive"],
            vocabulary,
        ),
        _product(
            "Adidas Ultraboost",
            180.00,
            "footwear",
            ["running", "premium"],
            vocabulary,
        ),
        _product(
            "Asics Gel Nimbus",
            75.00,
            "footwear",
            ["running", "stability", "cushioned"],
            vocabulary,
        ),
        _product(
            "New Balance Fresh Foam",
            69.99,
            "footwear",
            ["running", "comfortable", "wide fit"],
            vocabulary,
        ),
        _product(
            "Hoka Clifton 9",
            130.00,
            "footwear",
            ["running", "maximal cushion"],
            vocabulary,
        ),
        _product(
            "North Face Hiking Boot",
            89.99,
            "outdoor_gear",
            ["hiking", "waterproof", "durable"],
            vocabulary,
        ),
        _product(
            "Sony WH-1000XM5",
            349.00,
            "electronics",
            ["headphones", "noise cancelling"],
            vocabulary,
        ),
        _product(
            "Saucony Ride 16",
            74.99,
            "footwear",
            ["running", "versatile", "cushioned"],
            vocabulary,
        ),
        _product(
            "On Cloudrunner",
            139.99,
            "footwear",
            ["running", "lightweight"],
            vocabulary,
        ),
        _product(
            "Dell Inspiron 14",
            549.00,
            "electronics",
            ["laptop", "long battery", "fast", "usb c"],
            vocabulary,
        ),
        _product(
            "Lenovo Chromebook Flex",
            299.00,
            "electronics",
            ["laptop", "long battery", "lightweight"],
            vocabulary,
        ),
        _product(
            "Cloud Backup Pro",
            9.99,
            "electronics",
            ["subscription", "backup", "cloud"],
            vocabulary,
        ),
        _product(
            "Anker PowerCore 10000",
            49.99,
            "electronics",
            ["portable", "usb c", "rechargeable"],
            vocabulary,
        ),
        _product(
            "Merrell Moab 3 Storm",
            119.99,
            "outdoor_gear",
            ["hiking", "waterproof", "synthetic upper", "durable"],
            vocabulary,
        ),
        _product(
            "Trail Ridge Two Person Tent",
            149.00,
            "outdoor_gear",
            ["two person", "camping", "packable", "rain proof"],
            vocabulary,
        ),
        _product(
            "Columbia Rain Jacket",
            89.50,
            "clothing",
            ["waterproof", "packable", "light"],
            vocabulary,
        ),
        _product(
            "Patagonia Terrebonne Joggers",
            99.00,
            "clothing",
            ["athletic", "running", "lightweight", "stretchy"],
            vocabulary,
        ),
        _product(
            "Uniqlo Fleece Pullover",
            39.90,
            "clothing",
            ["warm", "soft", "cozy"],
            vocabulary,
        ),
        _product(
            "Cotopaxi Daypack",
            80.00,
            "outdoor_gear",
            ["travel friendly", "compact", "durable"],
            vocabulary,
        ),
    ]


def _load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _loaded_epoch(weights):
    if weights.get("best_epoch") is not None:
        return weights["best_epoch"]
    return weights.get("epoch", "unknown")


def _average_embedding(vocabulary, terms):
    vectors = []

    for term in terms:
        for token in _tokens(term):
            entry = vocabulary.get(token)
            if entry and isinstance(entry.get("embedding"), list):
                vectors.append(entry["embedding"])

    if not vectors:
        return [0.0 for _ in range(64)]

    return [
        sum(vector[dimension] for vector in vectors) / len(vectors)
        for dimension in range(64)
    ]


def _product(name, price, category, attributes, vocabulary):
    embedding_terms = [name, category]
    embedding_terms.extend(attributes)
    return {
        "name": name,
        "price": price,
        "category": category,
        "attributes": attributes,
        "embedding": _average_embedding(vocabulary, embedding_terms),
    }


def _tokens(text):
    token = []
    output = []
    for character in str(text).lower():
        if character.isalnum():
            token.append(character)
        else:
            if token:
                output.append("".join(token))
                token = []
    if token:
        output.append("".join(token))
    return output


def _calibrate_injection_phase(injection):
    phase = injection["phase"]
    parsed = injection["parsed"]
    tokens = {_normalize_token(token) for token in parsed.get("tokens", [])}

    if phase == "crystal" and tokens & {"something", "anything", "stuff", "thing", "things"}:
        if injection["temperature"] >= 0.20:
            return "liquid"

    return phase


def _calibrate_result_phase(raw_phase, injection_phase, psi, parsed_query):
    tokens = {_normalize_token(token) for token in parsed_query.get("tokens", [])}

    if injection_phase == "gas":
        return "gas"
    if injection_phase == "liquid":
        return "liquid"
    if injection_phase == "crystal":
        return "crystal"
    if tokens & {"something", "anything", "stuff", "thing", "things"}:
        return "liquid"
    return raw_phase


def _calibrate_ranked_products(ranked_products, parsed_query):
    """Blend field score with literal intent signals before presentation."""
    query_tokens = _query_signal_tokens(parsed_query.get("tokens", []))
    query_categories = _query_categories(parsed_query)
    category_weights = _query_category_weights(parsed_query)
    quality_signals = {
        _normalize_token(signal)
        for signal in parsed_query.get("quality", [])
    }

    calibrated = []
    for product in ranked_products:
        item = dict(product)
        breakdown = dict(item.get("score_breakdown", {}))
        hard_filtered = _hard_filtered(breakdown)

        if hard_filtered:
            calibrated_score = 0.0
            decisions = list(breakdown.get("decisions", []))
            decisions.append("Main pipeline calibration preserved hard filter.")
        else:
            product_tokens = _product_signal_tokens(item)
            lexical_score = _lexical_overlap_score(query_tokens, product_tokens, item)
            category_score = _category_match_score(
                query_categories,
                item,
                category_weights,
            )
            quality_score = _quality_match_score(quality_signals, product_tokens)
            field_score = max(float(item.get("score", 0.0)), 0.0)

            calibrated_score = (
                field_score
                + lexical_score
                + category_score
                + quality_score
            )
            decisions = list(breakdown.get("decisions", []))
            decisions.append(
                "Main pipeline calibration added lexical={lexical:.3f}, "
                "category={category:.3f}, quality={quality:.3f}.".format(
                    lexical=lexical_score,
                    category=category_score,
                    quality=quality_score,
                )
            )

        breakdown["decisions"] = decisions
        breakdown["final_score"] = calibrated_score
        item["score"] = calibrated_score
        item["score_breakdown"] = breakdown
        calibrated.append(item)

    calibrated.sort(key=lambda product: product["score"], reverse=True)
    return calibrated


def _hard_filtered(score_breakdown):
    price_constraint = score_breakdown.get("price_constraint", {})
    if price_constraint.get("passed") is False:
        return True

    for decision in score_breakdown.get("negation_filters", []):
        if decision.get("matched"):
            return True

    return False


def _query_signal_tokens(tokens):
    stopwords = {
        "a",
        "an",
        "and",
        "best",
        "for",
        "good",
        "not",
        "of",
        "or",
        "something",
        "the",
        "thing",
        "things",
        "to",
        "under",
        "without",
    }
    output = set()
    for token in tokens:
        normalized = _normalize_token(token)
        if not normalized or normalized in stopwords:
            continue
        if normalized.startswith("$") or normalized.isdigit():
            continue
        output.add(normalized)
    return output


def _product_signal_tokens(product):
    tokens = set(_tokens(product.get("name", "")))
    tokens.update(_tokens(product.get("category", "")))
    for attribute in product.get("attributes", []):
        tokens.update(_tokens(attribute))
    tokens.update(_inflected_tokens(tokens))
    return tokens


def _query_categories(parsed_query):
    category = parsed_query.get("category")
    tokens = {_normalize_token(token) for token in parsed_query.get("tokens", [])}
    categories = set()

    if category:
        categories.add(category)
    if tokens & {"running", "run", "shoe", "shoes", "sneaker", "sneakers"}:
        categories.add("footwear")
        categories.add("sports")
    if tokens & {"boot", "boots", "hiking", "waterproof", "camping"}:
        categories.add("footwear")
        categories.add("outdoor_gear")
    if tokens & {"laptop", "battery", "charger", "headphones", "electronics"}:
        categories.add("electronics")
    if tokens & {"athletic", "jacket", "shirt", "pants", "wear"}:
        categories.add("clothing")

    return categories


def _query_category_weights(parsed_query):
    category = parsed_query.get("category")
    tokens = {_normalize_token(token) for token in parsed_query.get("tokens", [])}
    weights = {}

    def add(category_name, weight):
        weights[category_name] = max(weights.get(category_name, 0.0), weight)

    if category:
        add(category, 1.0)

    outdoor_tokens = {"hiking", "hike", "trail", "camping", "camp", "outdoor"}
    footwear_tokens = {"running", "run", "shoe", "shoes", "sneaker", "sneakers"}
    boot_tokens = {"boot", "boots"}

    if tokens & outdoor_tokens:
        add("outdoor_gear", 2.5)
        add("footwear", 0.4)
    if tokens & boot_tokens:
        if tokens & outdoor_tokens:
            add("outdoor_gear", 2.8)
            add("footwear", 0.6)
        else:
            add("footwear", 1.4)
            add("outdoor_gear", 1.0)
    if tokens & footwear_tokens:
        add("footwear", 2.0)
    if tokens & {"laptop", "battery", "charger", "headphones", "electronics"}:
        add("electronics", 2.0)
    if tokens & {"athletic", "jacket", "shirt", "pants", "wear"}:
        add("clothing", 2.0)

    return weights


def _lexical_overlap_score(query_tokens, product_tokens, product):
    if not query_tokens:
        return 0.0

    expanded_product_tokens = set(product_tokens)
    category = product.get("category")
    if category == "footwear":
        expanded_product_tokens.update({"shoe", "shoes", "sneaker", "sneakers"})
    if category == "outdoor_gear":
        expanded_product_tokens.update({"outdoor", "gear", "hiking", "camping"})
    if category == "electronics":
        expanded_product_tokens.update({"electronics", "device"})
    if category == "clothing":
        expanded_product_tokens.update({"clothing", "wear", "athletic"})

    explicit_matches = query_tokens & product_tokens
    category_only_matches = (query_tokens & expanded_product_tokens) - explicit_matches
    return (
        2.0 * (len(explicit_matches) / len(query_tokens))
        + 0.4 * (len(category_only_matches) / len(query_tokens))
    )


def _inflected_tokens(tokens):
    output = set()
    for token in tokens:
        if len(token) > 3 and token.endswith("s"):
            output.add(token[:-1])
        if len(token) > 2:
            output.add(token + "s")
    return output


def _category_match_score(query_categories, product, category_weights=None):
    category = product.get("category")
    if category_weights and category in category_weights:
        return category_weights[category]
    if category in query_categories:
        return 1.0
    return 0.0


def _quality_match_score(quality_signals, product_tokens):
    if not quality_signals:
        return 0.0

    matches = 0
    for signal in quality_signals:
        signal_tokens = set(_tokens(signal))
        if signal_tokens and signal_tokens <= product_tokens:
            matches += 1
        elif signal == "longbattery" and {"long", "battery"} <= product_tokens:
            matches += 1

    return 0.4 * matches


def _normalize_token(token):
    return str(token).lower().replace("'", "").replace("-", "")


def _log_search(result, time_ms):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    ranked = result.get("results") or []
    top_result = ranked[0]["name"] if ranked else None
    entry = {
        "query": result["query"],
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "phase": result["phase"],
        "psi": float(result["psi"]),
        "iterations": int(result["iterations"]),
        "top_result": top_result,
        "time_ms": float(time_ms),
    }

    log = []
    if os.path.exists(SEARCH_LOG_PATH):
        try:
            existing = _load_json(SEARCH_LOG_PATH)
            if isinstance(existing, list):
                log = existing
        except (json.JSONDecodeError, OSError):
            log = []

    log.append(entry)
    with open(SEARCH_LOG_PATH, "w", encoding="utf-8") as handle:
        json.dump(log, handle, indent=2)
        handle.write("\n")


def main():
    components = initialize_engine()

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        run_interactive(components)
    else:
        run_test_searches(components)


if __name__ == "__main__":
    main()
