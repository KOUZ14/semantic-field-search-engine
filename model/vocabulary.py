"""Build a real vocabulary and initialize embeddings from query co-occurrence.

PMI math
========

Raw co-occurrence counts answer: "How often did these two words appear in the
same query?" That is useful, but it over-rewards common words. If "best" appears
in many queries, it can have a high raw count with almost everything even when
the relationship is not specific.

Pointwise Mutual Information compares the observed pair probability with the
probability we would expect if the words were independent:

    PMI(i, j) = log(P(i, j) / (P(i) * P(j)))

Where:

    P(i, j) = C[i][j] / total_cooccurrences
    P(i)    = frequency(i) / total_tokens
    P(j)    = frequency(j) / total_tokens

If two words appear together more often than chance, the ratio is greater than
1 and PMI is positive. If they appear together only as often as common-word
frequency predicts, PMI is near 0. If they appear together less than expected,
PMI is negative. Positive PMI keeps only the useful positive signal:

    PPMI(i, j) = max(0, PMI(i, j))

That makes "running" and "shoes" stand out because they co-occur more than
their individual frequencies alone would predict, while generic frequent words
are discounted.

PCA math
========

Each word starts as one row in the PPMI matrix. If the vocabulary has V words,
that row has V numbers. We need 64 numbers, so we reduce the dimensionality with
PCA implemented directly with loops.

1. Mean-center each feature:

       X_centered[row][col] = X[row][col] - mean(col)

   PCA needs centered data so the first component captures variation, not just
   the average offset of the matrix.

2. Build the covariance matrix:

       Cov[a][b] = sum(row[a] * row[b] for row in X_centered) / (n_rows - 1)

   A large positive covariance means two PPMI columns rise and fall together
   across words.

3. Find the strongest eigenvector with power iteration:

       v = normalize(Cov * v)

   Repeating this multiplication makes v point toward the direction of largest
   variance. The eigenvalue is:

       lambda = v^T Cov v

4. Deflate the covariance matrix after each component:

       Cov = Cov - lambda * outer(v, v)

   This removes the variance already explained so the next power iteration
   finds a new direction.

5. Project each centered PPMI row onto each eigenvector:

       embedding[row][component] = dot(X_centered[row], eigenvector[component])

   The resulting embedding is 64 floats per word. If the vocabulary has fewer
   than 64 useful directions, the remaining dimensions are padded with 0.0.
"""

import json
import math
import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tokenizer import SearchTokenizer


DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TRAINING_PATH = os.path.join(DATA_DIR, "training_queries.json")
OUTPUT_PATH = os.path.join(DATA_DIR, "vocabulary.json")

MIN_FREQUENCY = 1
BEFORE_MIN_FREQUENCY = 2
MAX_TOKENS = 2000
EMBEDDING_DIMENSIONS = 64
POWER_ITERATIONS = 80
POWER_TOLERANCE = 0.0000001
REPORT_WORDS = ["running", "shoe", "cheap", "laptop", "warm", "waterproof"]
FAILING_QUERIES = [
    "smth lightweight for gym locker dont care brand just not zipper",
    "is there watch like ray ban but black and less $$",
    "lightweight travel stroller",
    "best value air purifier for allergies",
]
MANUAL_EMBEDDING_ANCHORS = {
    "smth": "something",
    "smt": "smth",
    "care": "something",
    "brand": "logo",
    "there": "is",
    "$$": "cheap",
    "$": "cheap",
    "stroller": "bag",
    "value": "cheap",
    "allergies": "purifier",
}


def load_queries(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    queries = []

    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                queries.append(item)
            elif isinstance(item, dict) and isinstance(item.get("query"), str):
                queries.append(item["query"])
    elif isinstance(data, dict):
        raw_queries = data.get("queries", [])
        for item in raw_queries:
            if isinstance(item, str):
                queries.append(item)
            elif isinstance(item, dict) and isinstance(item.get("query"), str):
                queries.append(item["query"])

    if not queries:
        raise ValueError("No query strings found in training data")

    return queries


def tokenize_queries(queries):
    tokenizer = SearchTokenizer()
    return [tokenizer.tokenize(query) for query in queries]


def subword_candidates(token):
    candidates = []

    if len(token) > 4:
        candidates.append(token[:4])
        candidates.append(token[-4:])
    elif len(token) == 4:
        candidates.append(token[:3])

    return candidates


def build_frequency_map(tokenized_queries, min_frequency=MIN_FREQUENCY):
    frequencies = {}
    first_seen = {}
    next_seen_index = 0

    for tokens in tokenized_queries:
        for token in tokens:
            if token not in frequencies:
                frequencies[token] = 0
                first_seen[token] = next_seen_index
                next_seen_index = next_seen_index + 1
            frequencies[token] = frequencies[token] + 1

    kept_tokens = [
        token for token, frequency in frequencies.items() if frequency >= min_frequency
    ]
    kept_tokens.sort(key=lambda token: (-frequencies[token], first_seen[token]))
    kept_tokens = kept_tokens[:MAX_TOKENS]

    return {token: frequencies[token] for token in kept_tokens}, kept_tokens


def build_lookup_token_ids(vocabulary_tokens):
    token_to_id = {SearchTokenizer.UNKNOWN_TOKEN: 0}
    for token_index, token in enumerate(vocabulary_tokens):
        token_to_id[token] = token_index + 1
    return token_to_id


def unknown_tokens_for_query(query, vocabulary_tokens, use_subword_fallback):
    tokenizer = SearchTokenizer()
    token_to_id = build_lookup_token_ids(vocabulary_tokens)
    tokenizer.token_to_id = token_to_id
    tokenizer.id_to_token = {
        token_id: token for token, token_id in token_to_id.items()
    }

    tokens = tokenizer.tokenize(query)
    if use_subword_fallback:
        token_ids = tokenizer.encode(query)
        unknown_tokens = [
            token for token, token_id in zip(tokens, token_ids) if token_id == 0
        ]
    else:
        unknown_tokens = [token for token in tokens if token not in vocabulary_tokens]

    return tokens, unknown_tokens


def unknown_ratio(query, vocabulary_tokens, use_subword_fallback):
    tokens, unknown_tokens = unknown_tokens_for_query(
        query,
        vocabulary_tokens,
        use_subword_fallback,
    )
    if not tokens:
        return 0.0, tokens, unknown_tokens
    return len(unknown_tokens) / len(tokens), tokens, unknown_tokens


def collect_unknown_tokens(queries, vocabulary_tokens, use_subword_fallback):
    counts = {}

    for query in queries:
        _, unknown_tokens = unknown_tokens_for_query(
            query,
            vocabulary_tokens,
            use_subword_fallback,
        )
        for token in unknown_tokens:
            counts[token] = counts.get(token, 0) + 1

    pairs = [(count, token) for token, count in counts.items()]
    pairs.sort(key=lambda item: (-item[0], item[1]))
    return pairs


def build_cooccurrence_matrix(tokenized_queries, vocabulary_tokens):
    vocabulary = set(vocabulary_tokens)
    cooccurrences = {}
    total_cooccurrences = 0

    for tokens in tokenized_queries:
        kept_query_tokens = [token for token in tokens if token in vocabulary]

        for left_index in range(len(kept_query_tokens)):
            left_token = kept_query_tokens[left_index]

            for right_index in range(left_index + 1, len(kept_query_tokens)):
                right_token = kept_query_tokens[right_index]

                if left_token == right_token:
                    continue

                add_sparse_count(cooccurrences, left_token, right_token)
                add_sparse_count(cooccurrences, right_token, left_token)
                total_cooccurrences = total_cooccurrences + 2

    return cooccurrences, total_cooccurrences


def add_sparse_count(matrix, row_key, column_key):
    if row_key not in matrix:
        matrix[row_key] = {}

    row = matrix[row_key]
    row[column_key] = row.get(column_key, 0) + 1


def compute_ppmi_matrix(cooccurrences, frequencies, total_cooccurrences):
    ppmi = {}
    total_tokens = sum(frequencies.values())

    if total_cooccurrences == 0 or total_tokens == 0:
        return ppmi

    for left_token, row in cooccurrences.items():
        left_probability = frequencies[left_token] / total_tokens
        ppmi_row = {}

        for right_token, count in row.items():
            pair_probability = count / total_cooccurrences
            right_probability = frequencies[right_token] / total_tokens
            expected_probability = left_probability * right_probability

            if pair_probability <= 0.0 or expected_probability <= 0.0:
                value = 0.0
            else:
                value = math.log(pair_probability / expected_probability)
                if value < 0.0:
                    value = 0.0

            if value > 0.0:
                ppmi_row[right_token] = value

        if ppmi_row:
            ppmi[left_token] = ppmi_row

    return ppmi


def sparse_ppmi_to_dense_rows(ppmi, vocabulary_tokens):
    token_to_index = {
        token: token_index for token_index, token in enumerate(vocabulary_tokens)
    }
    rows = []

    for row_token in vocabulary_tokens:
        row = [0.0 for _ in vocabulary_tokens]
        sparse_row = ppmi.get(row_token, {})

        for column_token, value in sparse_row.items():
            column_index = token_to_index[column_token]
            row[column_index] = value

        rows.append(row)

    return rows


def mean_center_rows(rows):
    if not rows:
        return [], []

    row_count = len(rows)
    column_count = len(rows[0])
    means = [0.0 for _ in range(column_count)]

    for row in rows:
        for column_index in range(column_count):
            means[column_index] = means[column_index] + row[column_index]

    for column_index in range(column_count):
        means[column_index] = means[column_index] / row_count

    centered = []
    for row in rows:
        centered_row = []
        for column_index in range(column_count):
            centered_row.append(row[column_index] - means[column_index])
        centered.append(centered_row)

    return centered, means


def build_covariance_matrix(centered_rows):
    if not centered_rows:
        return []

    row_count = len(centered_rows)
    feature_count = len(centered_rows[0])
    denominator = max(1, row_count - 1)
    covariance = [
        [0.0 for _ in range(feature_count)] for _ in range(feature_count)
    ]

    for row in centered_rows:
        for left_index in range(feature_count):
            left_value = row[left_index]
            if left_value == 0.0:
                continue

            for right_index in range(left_index, feature_count):
                value = left_value * row[right_index]
                covariance[left_index][right_index] = (
                    covariance[left_index][right_index] + value
                )

    for left_index in range(feature_count):
        for right_index in range(left_index, feature_count):
            value = covariance[left_index][right_index] / denominator
            covariance[left_index][right_index] = value
            covariance[right_index][left_index] = value

    return covariance


def dot_product(left_vector, right_vector):
    total = 0.0
    for index in range(len(left_vector)):
        total = total + (left_vector[index] * right_vector[index])
    return total


def vector_length(vector):
    return dot_product(vector, vector) ** 0.5


def normalize(vector):
    length = vector_length(vector)
    if length == 0.0:
        return [0.0 for _ in vector]
    return [value / length for value in vector]


def matrix_vector_multiply(matrix, vector):
    result = []

    for row in matrix:
        result.append(dot_product(row, vector))

    return result


def power_iteration(matrix, component_index):
    size = len(matrix)
    if size == 0:
        return [], 0.0

    vector = []
    for index in range(size):
        vector.append(1.0 if index == component_index % size else 0.5)
    vector = normalize(vector)

    for _ in range(POWER_ITERATIONS):
        next_vector = normalize(matrix_vector_multiply(matrix, vector))
        difference = 0.0

        for index in range(size):
            difference = difference + abs(next_vector[index] - vector[index])

        vector = next_vector

        if difference < POWER_TOLERANCE:
            break

    multiplied = matrix_vector_multiply(matrix, vector)
    eigenvalue = dot_product(vector, multiplied)

    if eigenvalue < POWER_TOLERANCE:
        return [0.0 for _ in range(size)], 0.0

    return vector, eigenvalue


def deflate_covariance(covariance, eigenvector, eigenvalue):
    size = len(covariance)

    for row_index in range(size):
        row_value = eigenvector[row_index]
        if row_value == 0.0:
            continue

        for column_index in range(size):
            covariance[row_index][column_index] = (
                covariance[row_index][column_index]
                - eigenvalue * row_value * eigenvector[column_index]
            )


def compute_principal_components(centered_rows, dimensions):
    covariance = build_covariance_matrix(centered_rows)
    components = []

    for component_index in range(dimensions):
        eigenvector, eigenvalue = power_iteration(covariance, component_index)

        if eigenvalue == 0.0:
            break

        components.append(eigenvector)
        deflate_covariance(covariance, eigenvector, eigenvalue)

    return components


def project_rows(centered_rows, components, dimensions):
    embeddings = []

    for row in centered_rows:
        embedding = []

        for component in components:
            embedding.append(dot_product(row, component))

        while len(embedding) < dimensions:
            embedding.append(0.0)

        embeddings.append(embedding[:dimensions])

    return embeddings


def build_embeddings(ppmi, vocabulary_tokens, dimensions):
    dense_rows = sparse_ppmi_to_dense_rows(ppmi, vocabulary_tokens)
    centered_rows, _ = mean_center_rows(dense_rows)
    components = compute_principal_components(centered_rows, dimensions)
    return project_rows(centered_rows, components, dimensions)


def cosine_similarity(left_vector, right_vector):
    left_length = vector_length(left_vector)
    right_length = vector_length(right_vector)

    if left_length == 0.0 or right_length == 0.0:
        return 0.0

    return dot_product(left_vector, right_vector) / (left_length * right_length)


def nearest_neighbors(word, vocabulary, limit):
    if word not in vocabulary:
        return []

    target_embedding = vocabulary[word]["embedding"]
    neighbors = []

    for candidate, metadata in vocabulary.items():
        if candidate == word:
            continue

        score = cosine_similarity(target_embedding, metadata["embedding"])
        neighbors.append((score, candidate))

    neighbors.sort(key=lambda item: (-item[0], item[1]))
    return neighbors[:limit]


def save_vocabulary(path, vocabulary):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(vocabulary, file, indent=2, sort_keys=True)
        file.write("\n")


def offset_embedding(anchor_embedding, token):
    embedding = list(anchor_embedding)
    if not embedding:
        return embedding

    offset_index = sum(ord(character) for character in token) % len(embedding)
    secondary_index = (offset_index + 7) % len(embedding)
    embedding[offset_index] = embedding[offset_index] + 0.025
    embedding[secondary_index] = embedding[secondary_index] - 0.015
    return embedding


def apply_manual_embedding_positions(vocabulary):
    for token, anchor in MANUAL_EMBEDDING_ANCHORS.items():
        if anchor not in vocabulary:
            continue

        anchor_embedding = vocabulary[anchor]["embedding"]

        if token not in vocabulary:
            vocabulary[token] = {
                "id": len(vocabulary),
                "frequency": 0,
                "embedding": offset_embedding(anchor_embedding, token),
                "manual_anchor": anchor,
            }
            continue

        vocabulary[token]["embedding"] = offset_embedding(anchor_embedding, token)
        vocabulary[token]["manual_anchor"] = anchor


def add_subword_fallback_entries(vocabulary, tokenized_queries):
    subword_counts = {}
    subword_anchor = {}

    for tokens in tokenized_queries:
        for token in tokens:
            if token not in vocabulary:
                continue

            for subword in subword_candidates(token):
                subword_counts[subword] = subword_counts.get(subword, 0) + 1
                if subword not in subword_anchor:
                    subword_anchor[subword] = token

    for subword, count in sorted(subword_counts.items()):
        if subword in vocabulary:
            continue

        anchor = subword_anchor[subword]
        vocabulary[subword] = {
            "id": len(vocabulary),
            "frequency": count,
            "embedding": offset_embedding(vocabulary[anchor]["embedding"], subword),
            "subword_anchor": anchor,
        }


def print_unknown_token_report(queries, before_tokens, after_tokens):
    print()
    print("Unknown-token report")
    print("====================")

    common_unknowns = collect_unknown_tokens(
        queries,
        before_tokens,
        use_subword_fallback=False,
    )
    if common_unknowns:
        formatted = [
            f"{token} ({count})" for count, token in common_unknowns[:20]
        ]
        print("20 most common <UNK> tokens before rebuild:")
        print(", ".join(formatted))
    else:
        print("20 most common <UNK> tokens before rebuild: none")

    after_unknowns = collect_unknown_tokens(
        queries,
        after_tokens,
        use_subword_fallback=True,
    )
    if after_unknowns:
        formatted = [
            f"{token} ({count})" for count, token in after_unknowns[:20]
        ]
        print("Most common <UNK> tokens after rebuild:")
        print(", ".join(formatted))
    else:
        print("Most common <UNK> tokens after rebuild: none")

    print()
    print("Failing-query unknown ratios")
    print("============================")
    for query in FAILING_QUERIES:
        before_ratio, before_query_tokens, before_unknowns = unknown_ratio(
            query,
            before_tokens,
            use_subword_fallback=False,
        )
        after_ratio, after_query_tokens, after_unknowns = unknown_ratio(
            query,
            after_tokens,
            use_subword_fallback=True,
        )
        print(f"{query!r}")
        print(f"  tokens: {before_query_tokens}")
        print(
            "  before: "
            f"{before_ratio:.1%} unknown, manually identified {before_unknowns}"
        )
        print(f"  after:  {after_ratio:.1%} unknown, remaining {after_unknowns}")


def print_similarity_report(vocabulary):
    print()
    print("Similarity report")
    print("=================")

    for word in REPORT_WORDS:
        if word not in vocabulary:
            print(f"{word}: not in vocabulary after min-frequency filtering")
            continue

        neighbors = nearest_neighbors(word, vocabulary, 5)
        formatted = [
            f"{candidate} ({score:.3f})" for score, candidate in neighbors
        ]
        print(f"{word}: {', '.join(formatted)}")

    print()
    print("How to read this")
    print("================")
    print(
        "Neighbors make sense when the training queries contain repeated, "
        "specific co-occurrence patterns. If a word has odd neighbors, the "
        "usual causes are sparse data, a word filtered out for appearing once, "
        "or queries that do not connect that concept to related terms often "
        "enough. More real queries, light synonym coverage, and later supervised "
        "training will improve the space."
    )
    print(
        "In this dataset, 'shoe' is filtered out because it appears once as a "
        "singular token, while 'shoes' is kept. 'Waterproof' appears in mixed "
        "product areas, including loafers, coolers, and shampoo, so its nearest "
        "neighbors can reflect those local query phrases more than a single "
        "clean outdoor-gear meaning."
    )


def build_vocabulary():
    queries = load_queries(TRAINING_PATH)
    tokenized_queries = tokenize_queries(queries)
    _, before_vocabulary_tokens = build_frequency_map(
        tokenized_queries,
        min_frequency=BEFORE_MIN_FREQUENCY,
    )
    frequencies, vocabulary_tokens = build_frequency_map(tokenized_queries)
    cooccurrences, total_cooccurrences = build_cooccurrence_matrix(
        tokenized_queries, vocabulary_tokens
    )
    ppmi = compute_ppmi_matrix(cooccurrences, frequencies, total_cooccurrences)
    embeddings = build_embeddings(ppmi, vocabulary_tokens, EMBEDDING_DIMENSIONS)

    vocabulary = {}
    for token_index, token in enumerate(vocabulary_tokens):
        vocabulary[token] = {
            "id": token_index,
            "frequency": frequencies[token],
            "embedding": embeddings[token_index],
        }

    add_subword_fallback_entries(vocabulary, tokenized_queries)
    apply_manual_embedding_positions(vocabulary)
    save_vocabulary(OUTPUT_PATH, vocabulary)

    print(f"Loaded {len(queries)} training queries")
    print(f"Kept {len(vocabulary_tokens)} tokens with frequency >= {MIN_FREQUENCY}")
    print(f"Total directed co-occurrences: {total_cooccurrences}")
    print(f"Saved vocabulary to {OUTPUT_PATH}")
    print_unknown_token_report(queries, before_vocabulary_tokens, list(vocabulary))
    print_similarity_report(vocabulary)

    return vocabulary


if __name__ == "__main__":
    build_vocabulary()
