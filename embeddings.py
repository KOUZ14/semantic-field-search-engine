"""A tiny word embedding system.
"""

import random

from tokenizer import SearchTokenizer



TRAINING_SENTENCES = [
    "Best running shoe for under $80.",
    "Something warm to wear hiking, not too bulky.",
    "Cheap laptop that actually lasts!",
    "Water-resistant jacket at 20% off isn't too bulky.",
    "Women's trail-running shoes won't slip.",
]


# This is the vocabulary produced by SearchTokenizer after reading the training
# sentences above. The IDs are stable because the tokenizer assigns IDs in the
# order it first sees each token.
PASTED_VOCABULARY = {
    "<UNK>": 0,
    "best": 1,
    "running": 2,
    "shoe": 3,
    "for": 4,
    "under": 5,
    "$80": 6,
    "something": 7,
    "warm": 8,
    "to": 9,
    "wear": 10,
    "hiking": 11,
    "not": 12,
    "too": 13,
    "bulky": 14,
    "cheap": 15,
    "laptop": 16,
    "that": 17,
    "actually": 18,
    "lasts": 19,
    "water-resistant": 20,
    "water": 21,
    "resistant": 22,
    "jacket": 23,
    "at": 24,
    "20%": 25,
    "off": 26,
    "is": 27,
    "n't": 28,
    "women": 29,
    "'s": 30,
    "trail-running": 31,
    "trail": 32,
    "shoes": 33,
    "will": 34,
    "slip": 35,
}


EMBEDDING_DIMENSION = 64


def dot_product(left_vector, right_vector):
    """Return the dot product of two same-length vectors."""
    if len(left_vector) != len(right_vector):
        raise ValueError("dot_product needs vectors with the same length")

    total = 0.0

    for index in range(len(left_vector)):
        total = total + (left_vector[index] * right_vector[index])

    return total


def vector_length(vector):
    """Return the Euclidean length of one vector."""
    squared_length = dot_product(vector, vector)

    return squared_length ** 0.5


def cosine_similarity(left_vector, right_vector):
    """Return the cosine similarity between two same-length vectors."""
    left_length = vector_length(left_vector)

    right_length = vector_length(right_vector)

    if left_length == 0.0 or right_length == 0.0:
        return 0.0

    return dot_product(left_vector, right_vector) / (left_length * right_length)


class WordEmbeddingTable:
    """Map token IDs to random embedding vectors."""

    def __init__(self, token_to_id, dimension=EMBEDDING_DIMENSION, seed=7):
        self.token_to_id = dict(token_to_id)

        self.id_to_token = {
            token_id: token for token, token_id in self.token_to_id.items()
        }

        self.dimension = dimension

        self._random = random.Random(seed)

        self.embeddings = {}

        for token_id in self.id_to_token:
            self.embeddings[token_id] = self._random_vector()

    def _random_vector(self):
        vector = []

        for _ in range(self.dimension):
            vector.append(self._random.uniform(-1.0, 1.0))

        return vector

    def embedding_for_id(self, token_id):
        unknown_id = self.token_to_id["<UNK>"]

        return self.embeddings.get(token_id, self.embeddings[unknown_id])

    def embedding_for_token(self, token):
        unknown_id = self.token_to_id["<UNK>"]

        token_id = self.token_to_id.get(token, unknown_id)

        return self.embedding_for_id(token_id)

    def query_embedding(self, token_ids):
        if not token_ids:
            return [0.0 for _ in range(self.dimension)]

        total_vector = [0.0 for _ in range(self.dimension)]

        for token_id in token_ids:
            token_vector = self.embedding_for_id(token_id)

            for index in range(self.dimension):
                total_vector[index] = total_vector[index] + token_vector[index]

        count = len(token_ids)

        return [value / count for value in total_vector]

    def token_similarity(self, left_token, right_token):
        left_vector = self.embedding_for_token(left_token)

        right_vector = self.embedding_for_token(right_token)

        return cosine_similarity(left_vector, right_vector)


def build_tokenizer_from_training_sentences():
    tokenizer = SearchTokenizer()

    tokenizer.build_vocabulary(TRAINING_SENTENCES)

    return tokenizer



def run_demo():
    tokenizer = build_tokenizer_from_training_sentences()

    if tokenizer.token_to_id != PASTED_VOCABULARY:
        raise RuntimeError("PASTED_VOCABULARY no longer matches SearchTokenizer")

    embedding_table = WordEmbeddingTable(PASTED_VOCABULARY)

    print("Vocabulary copied from the tokenizer:")
    for token, token_id in sorted(PASTED_VOCABULARY.items(), key=lambda item: item[1]):
        print(f"{token_id:2d}: {token}")

    print()
    print("Random cosine similarities at initialization:")
    pairs = [
        ("running", "shoe"),
        ("laptop", "jacket"),
        ("warm", "bulky"),
        ("cheap", "20%"),
    ]

    for left_token, right_token in pairs:
        score = embedding_table.token_similarity(left_token, right_token)
        print(f"{left_token!r} vs {right_token!r}: {score:.4f}")

    query = "best running shoe for under $80"

    query_ids = tokenizer.encode(query)

    query_vector = embedding_table.query_embedding(query_ids)

    print()
    print("Query embedding from averaged token embeddings:")
    print(f"query: {query!r}")
    print(f"token IDs: {query_ids}")
    print(f"vector length: {len(query_vector)}")
    print(f"first 8 numbers: {[round(value, 4) for value in query_vector[:8]]}")
    print()



if __name__ == "__main__":
    run_demo()
