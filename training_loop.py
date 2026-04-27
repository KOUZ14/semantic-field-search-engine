"""Train a tiny query model with pure Python math.

The model is deliberately small enough that every gradient can be written out
directly:

1. Encoder: tokenize the query, look up one embedding per token, then average
   those embeddings into one query vector.
2. Four heads: category, price_max, quality_signals, and negations.
3. Loss: weighted sum of cross entropy, mean squared error, and binary cross
   entropy terms.
4. Backward pass: manually apply the chain rule from each loss back through the
   head weights, into the shared query vector, and finally into embeddings.

There is no NumPy, no PyTorch, and no autograd.
"""

import math
import random

from output_heads import CATEGORIES, QUALITY_SIGNALS
from tokenizer import SearchTokenizer


NEGATION_TERMS = [
    "bulky",
    "expensive",
    "leather",
    "slip",
    "noise",
    "heavy",
    "fragile",
    "scratchy",
]

PRICE_SCALE = 500.0
LEARNING_RATE = 0.01
EPOCHS = 100

LOSS_WEIGHTS = {
    "category": 1.0,
    "constraint": 0.5,
    "quality": 0.7,
    "negation": 0.7,
}


TRAINING_DATA = [
    (
        "best running shoes under $80",
        {
            "category": "footwear",
            "price_max": 80.0,
            "quality_signals": ["best", "comfortable"],
            "negations": [],
        },
    ),
    (
        "comfortable walking sneakers below $120",
        {
            "category": "footwear",
            "price_max": 120.0,
            "quality_signals": ["comfortable"],
            "negations": [],
        },
    ),
    (
        "trail shoes that won't slip under $150",
        {
            "category": "footwear",
            "price_max": 150.0,
            "quality_signals": ["durable"],
            "negations": ["slip"],
        },
    ),
    (
        "warm winter jacket not too bulky under $200",
        {
            "category": "clothing",
            "price_max": 200.0,
            "quality_signals": ["warm", "lightweight"],
            "negations": ["bulky"],
        },
    ),
    (
        "lightweight rain coat below $90",
        {
            "category": "clothing",
            "price_max": 90.0,
            "quality_signals": ["lightweight"],
            "negations": [],
        },
    ),
    (
        "comfortable hoodie that is not scratchy under $60",
        {
            "category": "clothing",
            "price_max": 60.0,
            "quality_signals": ["comfortable"],
            "negations": ["scratchy"],
        },
    ),
    (
        "cheap laptop that actually lasts under $700",
        {
            "category": "electronics",
            "price_max": 700.0,
            "quality_signals": ["long_lasting"],
            "negations": ["expensive"],
        },
    ),
    (
        "fast gaming laptop less than $1200",
        {
            "category": "electronics",
            "price_max": 1200.0,
            "quality_signals": ["fast"],
            "negations": [],
        },
    ),
    (
        "quiet bluetooth headphones under $100",
        {
            "category": "electronics",
            "price_max": 100.0,
            "quality_signals": ["quiet"],
            "negations": [],
        },
    ),
    (
        "noise cancelling headphones without heavy bass under $150",
        {
            "category": "electronics",
            "price_max": 150.0,
            "quality_signals": ["quiet"],
            "negations": ["heavy"],
        },
    ),
    (
        "durable backpack for commuting under $85",
        {
            "category": "accessories",
            "price_max": 85.0,
            "quality_signals": ["durable"],
            "negations": [],
        },
    ),
    (
        "lightweight laptop bag not leather below $110",
        {
            "category": "accessories",
            "price_max": 110.0,
            "quality_signals": ["lightweight"],
            "negations": ["leather"],
        },
    ),
    (
        "best travel wallet under $40",
        {
            "category": "accessories",
            "price_max": 40.0,
            "quality_signals": ["best"],
            "negations": [],
        },
    ),
    (
        "warm sleeping bag for camping under $180",
        {
            "category": "outdoor_gear",
            "price_max": 180.0,
            "quality_signals": ["warm"],
            "negations": [],
        },
    ),
    (
        "durable hiking tent below $250",
        {
            "category": "outdoor_gear",
            "price_max": 250.0,
            "quality_signals": ["durable"],
            "negations": [],
        },
    ),
    (
        "lightweight camping chair not fragile under $70",
        {
            "category": "outdoor_gear",
            "price_max": 70.0,
            "quality_signals": ["lightweight"],
            "negations": ["fragile"],
        },
    ),
    (
        "long lasting phone charger under $25",
        {
            "category": "electronics",
            "price_max": 25.0,
            "quality_signals": ["long_lasting"],
            "negations": [],
        },
    ),
    (
        "comfortable running socks under $20",
        {
            "category": "footwear",
            "price_max": 20.0,
            "quality_signals": ["comfortable"],
            "negations": [],
        },
    ),
    (
        "best insulated water bottle less than $35",
        {
            "category": "accessories",
            "price_max": 35.0,
            "quality_signals": ["best"],
            "negations": [],
        },
    ),
    (
        "warm hiking gloves not bulky under $45",
        {
            "category": "clothing",
            "price_max": 45.0,
            "quality_signals": ["warm", "lightweight"],
            "negations": ["bulky"],
        },
    ),
]


def print_chain_rule_explanation():
    print("Chain rule for this model")
    print("-------------------------")
    print("Each head starts with z = xW + b, where x is the encoder query vector.")
    print("If a loss L depends on z, then each weight gradient is:")
    print("  dL/dW[i][j] = dL/dz[j] * dz[j]/dW[i][j] = dL/dz[j] * x[i]")
    print("Each bias gradient is:")
    print("  dL/db[j] = dL/dz[j]")
    print("The gradient sent back into the shared encoder vector is:")
    print("  dL/dx[i] = sum_j dL/dz[j] * W[i][j]")
    print()
    print("For the encoder, x is the average of token embeddings:")
    print("  x[i] = (e_1[i] + e_2[i] + ... + e_n[i]) / n")
    print("So each token embedding receives:")
    print("  dL/de_token[i] = dL/dx[i] / n")
    print()
    print("Head-specific dL/dz shortcuts used below:")
    print("  softmax + cross entropy: dL/dz[j] = probability[j] - target[j]")
    print("  linear + mean squared error: dL/dz = 2 * (prediction - target)")
    print("  sigmoid + binary cross entropy: dL/dz[j] = probability[j] - target[j]")
    print()


def sigmoid(value):
    if value < -60.0:
        return 0.0
    if value > 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-value))


def softmax(logits):
    largest = max(logits)
    exponentials = []
    for logit in logits:
        exponentials.append(math.exp(logit - largest))

    total = sum(exponentials)
    return [value / total for value in exponentials]


def vector_of_zeros(length):
    return [0.0 for _ in range(length)]


def add_into(left, right):
    for index in range(len(left)):
        left[index] = left[index] + right[index]


def scale_vector(vector, scale):
    return [value * scale for value in vector]


def one_hot(label, labels):
    return [1.0 if item == label else 0.0 for item in labels]


def multi_hot(items, labels):
    item_set = set(items)
    return [1.0 if label in item_set else 0.0 for label in labels]


def cross_entropy(probabilities, target_index):
    probability = max(probabilities[target_index], 1e-12)
    return -math.log(probability)


def mean_squared_error(prediction, target):
    difference = prediction - target
    return difference * difference


def binary_cross_entropy(probabilities, targets):
    total = 0.0

    for probability, target in zip(probabilities, targets):
        clipped = min(max(probability, 1e-12), 1.0 - 1e-12)
        total = total - (
            target * math.log(clipped)
            + (1.0 - target) * math.log(1.0 - clipped)
        )

    return total / len(probabilities)


class LinearLayer:
    def __init__(self, input_dimension, output_dimension, random_generator):
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.weights = []
        self.bias = []

        for _ in range(input_dimension):
            row = []
            for _ in range(output_dimension):
                row.append(random_generator.uniform(-0.10, 0.10))
            self.weights.append(row)

        for _ in range(output_dimension):
            self.bias.append(0.0)

    def forward(self, input_vector):
        output = []

        for output_index in range(self.output_dimension):
            total = self.bias[output_index]

            for input_index in range(self.input_dimension):
                total = total + (
                    input_vector[input_index]
                    * self.weights[input_index][output_index]
                )

            output.append(total)

        return output

    def backward_and_update(self, input_vector, gradient_logits, learning_rate):
        gradient_input = vector_of_zeros(self.input_dimension)

        for input_index in range(self.input_dimension):
            for output_index in range(self.output_dimension):
                gradient_input[input_index] = gradient_input[input_index] + (
                    gradient_logits[output_index]
                    * self.weights[input_index][output_index]
                )

        for input_index in range(self.input_dimension):
            for output_index in range(self.output_dimension):
                gradient_weight = gradient_logits[output_index] * input_vector[input_index]
                self.weights[input_index][output_index] = (
                    self.weights[input_index][output_index]
                    - learning_rate * gradient_weight
                )

        for output_index in range(self.output_dimension):
            self.bias[output_index] = (
                self.bias[output_index]
                - learning_rate * gradient_logits[output_index]
            )

        return gradient_input


class TrainableAverageEncoder:
    def __init__(self, token_to_id, embedding_dimension, seed=17):
        self.token_to_id = token_to_id
        self.embedding_dimension = embedding_dimension
        random_generator = random.Random(seed)
        self.embeddings = []

        for _ in range(len(token_to_id)):
            vector = []
            for _ in range(embedding_dimension):
                vector.append(random_generator.uniform(-0.25, 0.25))
            self.embeddings.append(vector)

    def forward(self, token_ids):
        if not token_ids:
            return vector_of_zeros(self.embedding_dimension)

        query_vector = vector_of_zeros(self.embedding_dimension)

        for token_id in token_ids:
            token_embedding = self.embeddings[token_id]
            for index in range(self.embedding_dimension):
                query_vector[index] = query_vector[index] + token_embedding[index]

        token_count = len(token_ids)
        for index in range(self.embedding_dimension):
            query_vector[index] = query_vector[index] / token_count

        return query_vector

    def backward_and_update(self, token_ids, gradient_query_vector, learning_rate):
        if not token_ids:
            return

        token_count = len(token_ids)

        for token_id in token_ids:
            for index in range(self.embedding_dimension):
                gradient_embedding = gradient_query_vector[index] / token_count
                self.embeddings[token_id][index] = (
                    self.embeddings[token_id][index]
                    - learning_rate * gradient_embedding
                )


class QueryTrainingModel:
    def __init__(self, token_to_id, embedding_dimension=24, seed=23):
        random_generator = random.Random(seed)
        self.encoder = TrainableAverageEncoder(
            token_to_id,
            embedding_dimension,
            seed=seed + 1,
        )
        self.category_head = LinearLayer(
            embedding_dimension,
            len(CATEGORIES),
            random_generator,
        )
        self.constraint_head = LinearLayer(embedding_dimension, 1, random_generator)
        self.quality_head = LinearLayer(
            embedding_dimension,
            len(QUALITY_SIGNALS),
            random_generator,
        )
        self.negation_head = LinearLayer(
            embedding_dimension,
            len(NEGATION_TERMS),
            random_generator,
        )

    def forward(self, token_ids):
        query_vector = self.encoder.forward(token_ids)

        category_logits = self.category_head.forward(query_vector)
        constraint_output = self.constraint_head.forward(query_vector)
        quality_logits = self.quality_head.forward(query_vector)
        negation_logits = self.negation_head.forward(query_vector)

        return {
            "query_vector": query_vector,
            "category_logits": category_logits,
            "category_probabilities": softmax(category_logits),
            "price_max_scaled": constraint_output[0],
            "quality_logits": quality_logits,
            "quality_probabilities": [sigmoid(value) for value in quality_logits],
            "negation_logits": negation_logits,
            "negation_probabilities": [sigmoid(value) for value in negation_logits],
        }

    def train_one_example(self, token_ids, label, learning_rate):
        prediction = self.forward(token_ids)
        query_vector = prediction["query_vector"]

        category_target = one_hot(label["category"], CATEGORIES)
        category_index = CATEGORIES.index(label["category"])
        category_loss = cross_entropy(
            prediction["category_probabilities"],
            category_index,
        )
        gradient_category_logits = []
        for probability, target in zip(
            prediction["category_probabilities"],
            category_target,
        ):
            gradient_category_logits.append(
                LOSS_WEIGHTS["category"] * (probability - target)
            )

        price_target = label["price_max"] / PRICE_SCALE
        constraint_loss = mean_squared_error(
            prediction["price_max_scaled"],
            price_target,
        )
        gradient_constraint_logits = [
            LOSS_WEIGHTS["constraint"]
            * 2.0
            * (prediction["price_max_scaled"] - price_target)
        ]

        quality_target = multi_hot(label["quality_signals"], QUALITY_SIGNALS)
        quality_loss = binary_cross_entropy(
            prediction["quality_probabilities"],
            quality_target,
        )
        gradient_quality_logits = []
        for probability, target in zip(
            prediction["quality_probabilities"],
            quality_target,
        ):
            gradient_quality_logits.append(
                LOSS_WEIGHTS["quality"]
                * (probability - target)
                / len(QUALITY_SIGNALS)
            )

        negation_target = multi_hot(label["negations"], NEGATION_TERMS)
        negation_loss = binary_cross_entropy(
            prediction["negation_probabilities"],
            negation_target,
        )
        gradient_negation_logits = []
        for probability, target in zip(
            prediction["negation_probabilities"],
            negation_target,
        ):
            gradient_negation_logits.append(
                LOSS_WEIGHTS["negation"]
                * (probability - target)
                / len(NEGATION_TERMS)
            )

        gradient_query_vector = vector_of_zeros(len(query_vector))

        add_into(
            gradient_query_vector,
            self.category_head.backward_and_update(
                query_vector,
                gradient_category_logits,
                learning_rate,
            ),
        )
        add_into(
            gradient_query_vector,
            self.constraint_head.backward_and_update(
                query_vector,
                gradient_constraint_logits,
                learning_rate,
            ),
        )
        add_into(
            gradient_query_vector,
            self.quality_head.backward_and_update(
                query_vector,
                gradient_quality_logits,
                learning_rate,
            ),
        )
        add_into(
            gradient_query_vector,
            self.negation_head.backward_and_update(
                query_vector,
                gradient_negation_logits,
                learning_rate,
            ),
        )

        self.encoder.backward_and_update(token_ids, gradient_query_vector, learning_rate)

        total_loss = (
            LOSS_WEIGHTS["category"] * category_loss
            + LOSS_WEIGHTS["constraint"] * constraint_loss
            + LOSS_WEIGHTS["quality"] * quality_loss
            + LOSS_WEIGHTS["negation"] * negation_loss
        )

        return total_loss


def build_dataset():
    tokenizer = SearchTokenizer()
    queries = []

    for query, _label in TRAINING_DATA:
        queries.append(query)

    tokenizer.build_vocabulary(queries)

    dataset = []
    for query, label in TRAINING_DATA:
        dataset.append(
            {
                "query": query,
                "tokens": tokenizer.tokenize(query),
                "token_ids": tokenizer.encode(query),
                "label": label,
            }
        )

    return tokenizer, dataset


def average_loss(model, dataset):
    total = 0.0

    for example in dataset:
        prediction = model.forward(example["token_ids"])
        label = example["label"]

        category_index = CATEGORIES.index(label["category"])
        category_loss = cross_entropy(
            prediction["category_probabilities"],
            category_index,
        )

        price_target = label["price_max"] / PRICE_SCALE
        constraint_loss = mean_squared_error(
            prediction["price_max_scaled"],
            price_target,
        )

        quality_loss = binary_cross_entropy(
            prediction["quality_probabilities"],
            multi_hot(label["quality_signals"], QUALITY_SIGNALS),
        )

        negation_loss = binary_cross_entropy(
            prediction["negation_probabilities"],
            multi_hot(label["negations"], NEGATION_TERMS),
        )

        total = total + (
            LOSS_WEIGHTS["category"] * category_loss
            + LOSS_WEIGHTS["constraint"] * constraint_loss
            + LOSS_WEIGHTS["quality"] * quality_loss
            + LOSS_WEIGHTS["negation"] * negation_loss
        )

    return total / len(dataset)


def best_label(labels, probabilities):
    best_index = 0

    for index in range(1, len(labels)):
        if probabilities[index] > probabilities[best_index]:
            best_index = index

    return labels[best_index]


def labels_above_threshold(labels, probabilities, threshold=0.5):
    output = []

    for label, probability in zip(labels, probabilities):
        if probability >= threshold:
            output.append(label)

    return output


def print_prediction_preview(model, tokenizer, query):
    token_ids = tokenizer.encode(query)
    prediction = model.forward(token_ids)

    print()
    print(f"Preview query: {query!r}")
    print(
        "  category:",
        best_label(CATEGORIES, prediction["category_probabilities"]),
    )
    print("  price_max:", round(prediction["price_max_scaled"] * PRICE_SCALE, 2))
    print(
        "  quality:",
        labels_above_threshold(
            QUALITY_SIGNALS,
            prediction["quality_probabilities"],
        ),
    )
    print(
        "  negations:",
        labels_above_threshold(
            NEGATION_TERMS,
            prediction["negation_probabilities"],
        ),
    )


def train():
    print_chain_rule_explanation()

    tokenizer, dataset = build_dataset()
    model = QueryTrainingModel(tokenizer.token_to_id)

    print(f"Training examples: {len(dataset)}")
    print(f"Vocabulary size: {len(tokenizer.token_to_id)}")
    print(f"Learning rate: {LEARNING_RATE}")
    print()
    print("Epoch losses")

    for epoch in range(1, EPOCHS + 1):
        for example in dataset:
            model.train_one_example(
                example["token_ids"],
                example["label"],
                LEARNING_RATE,
            )

        if epoch == 1 or epoch % 10 == 0:
            loss = average_loss(model, dataset)
            print(f"  epoch {epoch:3d}: {loss:.4f}")

    print_prediction_preview(model, tokenizer, "warm hiking gloves not bulky under $45")
    print_prediction_preview(model, tokenizer, "quiet bluetooth headphones under $100")


if __name__ == "__main__":
    train()
