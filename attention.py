"""Scaled dot-product attention built from basic arithmetic.

The code intentionally uses plain Python lists and loops. There is no PyTorch,
no model framework, and no hidden matrix operation. Each vector is just a list
of floats.
"""

import math


def dot_product(left_vector, right_vector):
    """Return the dot product of two same-length vectors."""
    if len(left_vector) != len(right_vector):
        raise ValueError("dot_product needs vectors with the same length")

    total = 0.0

    for index in range(len(left_vector)):
        total = total + (left_vector[index] * right_vector[index])

    return total


def softmax(scores):
    """Turn raw scores into positive weights that add up to 1."""
    if not scores:
        return []

    # Subtract the largest score before exponentiating. This keeps the same
    # answer mathematically, but avoids huge exp() values.
    largest_score = max(scores)

    exponentials = []
    for score in scores:
        exponentials.append(math.exp(score - largest_score))

    total = sum(exponentials)

    return [value / total for value in exponentials]


def weighted_sum(weights, value_vectors):
    """Blend value vectors together using one attention-weight per vector."""
    if len(weights) != len(value_vectors):
        raise ValueError("weighted_sum needs one weight per value vector")

    if not value_vectors:
        return []

    dimension = len(value_vectors[0])
    output_vector = [0.0 for _ in range(dimension)]

    for vector_index in range(len(value_vectors)):
        value_vector = value_vectors[vector_index]

        if len(value_vector) != dimension:
            raise ValueError("all value vectors must have the same length")

        weight = weights[vector_index]

        for dimension_index in range(dimension):
            output_vector[dimension_index] = (
                output_vector[dimension_index]
                + (weight * value_vector[dimension_index])
            )

    return output_vector


def scaled_dot_product_attention(token_vectors):
    """Return contextual vectors and the attention weights used to build them.

    For this small teaching implementation, every input token vector is used as
    its own query, key, and value vector:

    - query: what the current token is looking for
    - key: what another token offers for matching
    - value: the information copied from that other token

    Production transformers usually learn separate projection matrices for Q,
    K, and V. The arithmetic below is the same core attention operation.
    """
    if not token_vectors:
        return [], []

    dimension = len(token_vectors[0])
    if dimension == 0:
        raise ValueError("token vectors cannot be empty")

    for vector in token_vectors:
        if len(vector) != dimension:
            raise ValueError("all token vectors must have the same length")

    scale = math.sqrt(dimension)

    all_context_vectors = []
    all_attention_weights = []

    for query_vector in token_vectors:
        raw_scores = []

        for key_vector in token_vectors:
            similarity = dot_product(query_vector, key_vector)
            scaled_score = similarity / scale
            raw_scores.append(scaled_score)

        attention_weights = softmax(raw_scores)
        context_vector = weighted_sum(attention_weights, token_vectors)

        all_attention_weights.append(attention_weights)
        all_context_vectors.append(context_vector)

    return all_context_vectors, all_attention_weights


def strongest_attention_pairs(tokens, attention_weights, how_many=3):
    """Return the strongest non-self attention links for display."""
    pairs = []

    for from_index in range(len(tokens)):
        for to_index in range(len(tokens)):
            if from_index == to_index:
                continue

            pairs.append(
                (
                    attention_weights[from_index][to_index],
                    tokens[from_index],
                    tokens[to_index],
                )
            )

    pairs.sort(reverse=True)

    return pairs[:how_many]


DEMO_TOKENS = ["best", "running", "shoe", "for", "under", "$80"]

# Five deliberately readable dimensions:
# [quality, activity, product, shopping-intent, price-limit]
DEMO_TOKEN_VECTORS = [
    [2.0, 0.0, 0.0, 1.0, 0.0],  # best
    [0.0, 2.0, 1.0, 0.0, 0.0],  # running
    [0.0, 1.0, 2.0, 0.0, 0.0],  # shoe
    [0.0, 0.0, 0.0, 2.0, 1.0],  # for
    [0.0, 0.0, 0.0, 1.0, 2.0],  # under
    [0.0, 0.0, 0.0, 0.0, 3.0],  # $80
]


def print_formula_walkthrough():
    print("Scaled dot-product attention, line by line:")
    print("1. Start with one vector per token.")
    print("2. For token i, use its vector as the query q_i.")
    print("3. For every token j, use its vector as the key k_j.")
    print("4. Compute dot(q_i, k_j): multiply matching dimensions and add them.")
    print("5. Divide by sqrt(vector_dimension) so scores do not get too large.")
    print("6. Apply softmax so each score becomes a weight between 0 and 1.")
    print("7. Build the new token vector as sum(weight_j * value_j).")
    print("8. The result is the old token plus a weighted blend of nearby meaning.")


def run_demo():
    print_formula_walkthrough()

    print()
    print("Demo query: 'best running shoe for under $80'")
    print("Vector dimensions: [quality, activity, product, shopping-intent, price-limit]")

    context_vectors, attention_weights = scaled_dot_product_attention(
        DEMO_TOKEN_VECTORS
    )

    print()
    print("Attention weights:")
    header = "from \\ to".ljust(10)
    for token in DEMO_TOKENS:
        header = header + token.rjust(10)
    print(header)

    for row_index in range(len(DEMO_TOKENS)):
        row = DEMO_TOKENS[row_index].ljust(10)
        for weight in attention_weights[row_index]:
            row = row + f"{weight:10.3f}"
        print(row)

    print()
    print("Strongest non-self attention links:")
    for weight, from_token, to_token in strongest_attention_pairs(
        DEMO_TOKENS, attention_weights, how_many=8
    ):
        print(f"{from_token!r} attends to {to_token!r}: {weight:.3f}")

    print()
    print("Contextual vectors, rounded:")
    for token, vector in zip(DEMO_TOKENS, context_vectors):
        rounded_vector = [round(value, 3) for value in vector]
        print(f"{token!r}: {rounded_vector}")

    print()
    print("Plain English:")
    print(
        "Attention compares each token's numbers to every other token's numbers. "
        "Large dot products mean two vectors share strong dimensions, so softmax "
        "gives those pairs larger weights. The final vector for each token is a "
        "weighted average of all token vectors, which lets 'running' pull in "
        "'shoe' product meaning and lets 'under' pull in '$80' price-limit meaning."
    )


if __name__ == "__main__":
    run_demo()
