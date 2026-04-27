"""One tiny transformer-style encoder block built with plain Python loops.

The block combines the project pieces in this order:

1. Token IDs -> embedding vectors.
2. Full-sequence scaled dot-product attention.
3. Feedforward layer: matrix multiply, ReLU, matrix multiply.
4. Mean pooling to one vector for the whole query.

There is no NumPy, no PyTorch, and no hidden matrix helper. Matrices are nested
lists, vectors are lists of floats, and every multiplication is done in loops.
"""

import random

from attention import scaled_dot_product_attention
from embeddings import (
    EMBEDDING_DIMENSION,
    PASTED_VOCABULARY,
    WordEmbeddingTable,
    build_tokenizer_from_training_sentences,
)


FEEDFORWARD_HIDDEN_DIMENSION = 16


def shape_of_matrix(matrix):
    """Return (rows, columns) for a list-of-lists matrix."""
    if not matrix:
        return (0, 0)

    return (len(matrix), len(matrix[0]))


def matrix_multiply(left_matrix, right_matrix):
    """Multiply two matrices by hand.

    left_matrix has shape rows x shared_dimension.
    right_matrix has shape shared_dimension x columns.
    The output has shape rows x columns.
    """
    left_rows, left_columns = shape_of_matrix(left_matrix)
    right_rows, right_columns = shape_of_matrix(right_matrix)

    if left_columns != right_rows:
        raise ValueError(
            "matrix_multiply needs left columns to equal right rows: "
            f"{left_columns} != {right_rows}"
        )

    output = []

    for row_index in range(left_rows):
        output_row = []

        for column_index in range(right_columns):
            total = 0.0

            for shared_index in range(left_columns):
                total = total + (
                    left_matrix[row_index][shared_index]
                    * right_matrix[shared_index][column_index]
                )

            output_row.append(total)

        output.append(output_row)

    return output


def relu(value):
    """Return value if it is positive, otherwise return 0."""
    if value > 0.0:
        return value

    return 0.0


def relu_matrix(matrix):
    """Apply ReLU to every number in a matrix."""
    output = []

    for row in matrix:
        output_row = []

        for value in row:
            output_row.append(relu(value))

        output.append(output_row)

    return output


def average_rows(matrix, dimension):
    """Average rows into one vector."""
    if not matrix:
        return [0.0 for _ in range(dimension)]

    output = [0.0 for _ in range(dimension)]

    for row in matrix:
        for index in range(dimension):
            output[index] = output[index] + row[index]

    row_count = len(matrix)

    return [value / row_count for value in output]


def build_weight_matrix(rows, columns, seed):
    """Create a deterministic weight matrix for the teaching demo."""
    random_generator = random.Random(seed)
    matrix = []

    for _ in range(rows):
        row = []

        for _ in range(columns):
            # Small weights keep the numbers readable after two multiplications.
            row.append(random_generator.uniform(-0.25, 0.25))

        matrix.append(row)

    return matrix


class EncoderBlock:
    """A single encoder block with attention and a two-layer feedforward block."""

    def __init__(
        self,
        embedding_table,
        embedding_dimension=EMBEDDING_DIMENSION,
        hidden_dimension=FEEDFORWARD_HIDDEN_DIMENSION,
        seed=11,
    ):
        self.embedding_table = embedding_table
        self.embedding_dimension = embedding_dimension
        self.hidden_dimension = hidden_dimension
        self.feedforward_weights_1 = build_weight_matrix(
            embedding_dimension,
            hidden_dimension,
            seed,
        )
        self.feedforward_weights_2 = build_weight_matrix(
            hidden_dimension,
            embedding_dimension,
            seed + 1,
        )

    def embed_tokens(self, token_ids):
        embedded_tokens = []

        for token_id in token_ids:
            embedded_tokens.append(self.embedding_table.embedding_for_id(token_id))

        return embedded_tokens

    def encode(self, token_ids):
        """Return a detailed trace and the final query vector."""
        embeddings = self.embed_tokens(token_ids)

        attention_output, attention_weights = scaled_dot_product_attention(embeddings)

        if attention_output:
            feedforward_hidden_raw = matrix_multiply(
                attention_output,
                self.feedforward_weights_1,
            )
            feedforward_hidden_relu = relu_matrix(feedforward_hidden_raw)
            feedforward_output = matrix_multiply(
                feedforward_hidden_relu,
                self.feedforward_weights_2,
            )
        else:
            feedforward_hidden_raw = []
            feedforward_hidden_relu = []
            feedforward_output = []

        query_vector = average_rows(feedforward_output, self.embedding_dimension)

        return {
            "token_ids": token_ids,
            "embeddings": embeddings,
            "attention_weights": attention_weights,
            "attention_output": attention_output,
            "feedforward_weights_1": self.feedforward_weights_1,
            "feedforward_hidden_raw": feedforward_hidden_raw,
            "feedforward_hidden_relu": feedforward_hidden_relu,
            "feedforward_weights_2": self.feedforward_weights_2,
            "feedforward_output": feedforward_output,
            "query_vector": query_vector,
        }


def rounded_vector(vector, how_many=8):
    return [round(value, 4) for value in vector[:how_many]]


def print_matrix_preview(name, matrix, row_labels=None, how_many=8, max_rows=None):
    rows, columns = shape_of_matrix(matrix)
    print(f"{name}: shape ({rows}, {columns})")

    if not matrix:
        print("  []")
        return

    rows_to_print = rows
    if max_rows is not None:
        rows_to_print = min(rows, max_rows)

    for row_index in range(rows_to_print):
        row = matrix[row_index]
        label = f"row {row_index}"
        if row_labels is not None:
            label = f"{row_labels[row_index]!r}"

        print(f"  {label}: first {how_many} numbers {rounded_vector(row, how_many)}")

    if rows_to_print < rows:
        print(f"  ... {rows - rows_to_print} more rows not shown")


def print_attention_table(tokens, attention_weights):
    print(f"attention weights: shape {shape_of_matrix(attention_weights)}")

    header = "from \\ to".ljust(12)
    for token in tokens:
        header = header + token.rjust(10)
    print(header)

    for row_index, token in enumerate(tokens):
        row = token.ljust(12)

        for weight in attention_weights[row_index]:
            row = row + f"{weight:10.3f}"

        print(row)


def run_demo():
    query = "best running shoe for under $80"

    tokenizer = build_tokenizer_from_training_sentences()
    embedding_table = WordEmbeddingTable(PASTED_VOCABULARY, seed=7)
    encoder = EncoderBlock(embedding_table)

    tokens = tokenizer.tokenize(query)
    token_ids = tokenizer.encode(query)
    trace = encoder.encode(token_ids)

    print("Single encoder block demo")
    print(f"query: {query!r}")
    print()

    print("Step 1: tokenize and encode")
    print(f"tokens: {tokens}")
    print(f"token IDs: {token_ids}")
    print(f"input shape: ({len(token_ids)},) meaning {len(token_ids)} token IDs")
    print()

    print("Step 2: embedding lookup")
    print(
        "Each token ID becomes one 64-number vector from WordEmbeddingTable. "
        "This creates the token matrix used by attention."
    )
    print_matrix_preview("embedding matrix", trace["embeddings"], tokens)
    print()

    print("Step 3: full-sequence attention")
    print(
        "Every token vector is compared with every other token vector using a "
        "dot product divided by sqrt(64), then softmax turns those scores into "
        "weights. Each output row is a weighted sum of all six embedding rows."
    )
    print_attention_table(tokens, trace["attention_weights"])
    print_matrix_preview("attention output", trace["attention_output"], tokens)
    print()

    print("Step 4: feedforward matrix multiply 1")
    print(
        "attention output (6, 64) multiplied by W1 (64, 16) gives hidden values "
        "with shape (6, 16)."
    )
    print_matrix_preview("W1", trace["feedforward_weights_1"], how_many=6, max_rows=4)
    print_matrix_preview("hidden before ReLU", trace["feedforward_hidden_raw"], tokens)
    print()

    print("Step 5: ReLU by hand")
    print("ReLU keeps positive numbers and replaces negative numbers with 0.")
    print_matrix_preview("hidden after ReLU", trace["feedforward_hidden_relu"], tokens)
    print()

    print("Step 6: feedforward matrix multiply 2")
    print(
        "ReLU output (6, 16) multiplied by W2 (16, 64) returns one 64-number "
        "vector per token."
    )
    print_matrix_preview("W2", trace["feedforward_weights_2"], how_many=8, max_rows=4)
    print_matrix_preview("feedforward output", trace["feedforward_output"], tokens)
    print()

    print("Step 7: mean pool to one query vector")
    print(
        "Average the six feedforward output rows dimension by dimension. The "
        "result is one 64-number vector representing the whole query."
    )
    query_vector = trace["query_vector"]
    print(f"query vector shape: ({len(query_vector)},)")
    print(f"query vector first 16 numbers: {rounded_vector(query_vector, 16)}")
    print(f"full query vector: {[round(value, 4) for value in query_vector]}")


if __name__ == "__main__":
    run_demo()
