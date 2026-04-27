"""Pure-Python trainer for the query model.

This file intentionally uses only the Python standard library. Lists are used
as vectors and matrices, and every gradient is computed by hand.

Gradient derivations
====================

Notation:

    X       token embedding matrix, shape tokens x d
    Wq,Wk,Wv attention projection matrices, each d x d
    Q,K,V   projected token matrices
    S       attention scores, S[i][j] = Q[i] dot K[j] / sqrt(d)
    A       softmax(S), one distribution per token
    C       attention output, C[i] = sum_j A[i][j] * V[j]
    Hraw    C W1 + b1
    H       relu(Hraw)
    F       H W2 + b2
    x       mean_pool(F), one vector for the query

Output heads:

    category logits zc = x Wc + bc + lexical_category_prior, probabilities pc = softmax(zc)
    price prediction r = x Wp + bp
    quality logits zq = x Wquality + bquality, probabilities pq = sigmoid(zq)
    negation logits zn = x Wneg + bneg, probabilities pn = sigmoid(zn)

Losses:

    L_category = -sum_j y[j] * log(pc[j] + eps)
    L_price    = (target_price - r)^2
    L_bce      = average_j -y[j] log(p[j] + eps) + (1-y[j]) log(1-p[j] + eps)

The total loss is:

    L = 1.0 L_category + 0.5 L_price + 0.3 L_quality + 0.3 L_negation

Category has the highest weight because the category is the routing decision for
search. A wrong category sends the query to the wrong product space, while price,
quality, and negation refine ranking inside that space. The smaller auxiliary
weights keep those useful signals from overwhelming the primary classifier.

Head gradients:

1. Softmax + cross entropy:

       pc[j] = exp(zc[j]) / sum_k exp(zc[k])
       L = -sum_j y[j] log(pc[j])
       dL/dzc[j] = pc[j] - y[j]

2. Linear price + MSE:

       L = (r - t)^2
       dL/dr = 2(r - t)

3. Sigmoid + binary cross entropy:

       p[j] = 1 / (1 + exp(-z[j]))
       L = -y[j]log(p[j]) - (1-y[j])log(1-p[j])
       dL/dz[j] = p[j] - y[j]

4. Any linear layer z = xW + b:

       dz[j]/dW[i][j] = x[i]
       dL/dW[i][j] = dL/dz[j] * x[i]
       dL/db[j] = dL/dz[j]
       dL/dx[i] = sum_j dL/dz[j] * W[i][j]

   The lexical category prior is a fixed supervised feature estimated from the
   training split. It is added to the category logits, so it changes the
   prediction, but it has no trainable weights and therefore no gradient.

Encoder gradients:

5. Mean pool:

       x[k] = (1/n) sum_i F[i][k]
       dL/dF[i][k] = dL/dx[k] / n

6. ReLU:

       H[i][j] = max(0, Hraw[i][j])
       dL/dHraw[i][j] = dL/dH[i][j] if Hraw[i][j] > 0 else 0

7. Feedforward matrix multiplies use the same linear-layer rule row by row.

8. Attention value path:

       C[i][k] = sum_j A[i][j] V[j][k]
       dL/dA[i][j] += sum_k dL/dC[i][k] * V[j][k]
       dL/dV[j][k] += sum_i dL/dC[i][k] * A[i][j]

9. Softmax attention rows:

       dA[j]/dS[k] = A[j] * (1 if j == k else 0 - A[k])
       dL/dS[k] = A[k] * (dL/dA[k] - sum_j dL/dA[j] * A[j])

10. Score path:

       S[i][j] = Q[i] dot K[j] / sqrt(d)
       dL/dQ[i][k] += dL/dS[i][j] * K[j][k] / sqrt(d)
       dL/dK[j][k] += dL/dS[i][j] * Q[i][k] / sqrt(d)

11. Attention projections:

       Q = X Wq, K = X Wk, V = X Wv
       dL/dWq[a][b] += sum_i X[i][a] * dL/dQ[i][b]
       dL/dX[i][a]  += sum_b dL/dQ[i][b] * Wq[a][b]

    The same rule is used for Wk and Wv. The embedding matrix receives dL/dX
    added into the row for each token ID.

Momentum update:

    regularized_gradient = gradient + lambda * w
    v = 0.9 * v + learning_rate * regularized_gradient
    w = w - v

Momentum keeps a moving average of recent gradient directions. It damps
oscillation across noisy mini-batches and builds speed in directions that stay
consistent, which usually reaches a better solution faster than plain gradient
descent with the same learning rate.

Learning rate:

    The default learning rate is 0.001 instead of 0.01. A smaller step size
    moves parameters more carefully along the loss surface, reducing the chance
    that one update jumps past a good low-loss region and lands on the other
    side with worse loss. Every 20 epochs the rate is multiplied by 0.5, so
    training can still make useful early progress and then switch to finer
    adjustments once it is near a better solution.

L2 regularization:

    Weight matrices use gradient + lambda * w with lambda = 0.001. This is the
    gradient of adding (lambda / 2) * sum_i w_i^2 to the data loss, because
    d/dw_i of that penalty is lambda * w_i. It penalizes large weights and slows
    overfitting by preferring simpler parameter settings unless the data loss
    improves enough to justify larger weights.

    L2 is equivalent to a zero-mean Gaussian prior on weights under maximum a
    posteriori estimation. Bayes gives:

        argmax_w log p(data | w) + log p(w)

    If p(w) is Gaussian with mean 0 and variance sigma^2, then:

        log p(w) = constant - sum_i w_i^2 / (2 * sigma^2)

    Maximizing the posterior is therefore the same as minimizing negative
    log-likelihood plus sum_i w_i^2 / (2 * sigma^2). Matching this to
    (lambda / 2) * sum_i w_i^2 gives lambda = 1 / sigma^2.

Early stopping:

    Validation intent match estimates whether the model is improving on the
    search behavior that matters: category routing, constraint extraction,
    negation quality, and quality signal extraction. Loss is still printed each
    epoch because it is useful diagnostic information, but checkpoints and
    early stopping follow intent match instead of raw loss.
"""

import copy
import json
import math
import os
import random
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tokenizer import SearchTokenizer


CATEGORY_LOSS_WEIGHT = 1.0
PRICE_LOSS_WEIGHT = 0.5
QUALITY_LOSS_WEIGHT = 0.3
NEGATION_LOSS_WEIGHT = 0.3
MOMENTUM = 0.9
L2_REGULARIZATION = 0.001
EARLY_STOPPING_PATIENCE = 30
LR_DECAY_INTERVAL = 20
LR_DECAY_FACTOR = 0.5
PRICE_NORMALIZER = 1000.0
EPSILON = 0.000000001
TARGET_CATEGORY_ACCURACY = 0.80
PRICE_CONSTRAINT_TOLERANCE = 25.0
PRICE_NO_CONSTRAINT_TOLERANCE = 25.0
QUALITY_INTENT_THRESHOLD = 0.50
NEGATION_INTENT_THRESHOLD = 0.50
INTENT_CATEGORY_WEIGHT = 0.4
INTENT_CONSTRAINT_WEIGHT = 0.3
INTENT_NEGATION_WEIGHT = 0.2
INTENT_QUALITY_WEIGHT = 0.1
HEAD_RETRAIN_EPOCHS = 50
HEAD_RETRAIN_LEARNING_RATE = 0.0001
HEAD_RETRAIN_TRAINABLE_NAMES = {
    "W_quality",
    "b_quality",
    "W_negation",
    "b_negation",
}
LABEL_SMOOTHING_NEGATIVE = 0.1
LABEL_SMOOTHING_POSITIVE = 0.9
NEGATION_POSITIVE_CLASS_WEIGHT = 4.0
NEGATION_NEGATIVE_CLASS_WEIGHT = 1.0
HEAD_RETRAIN_RECALL_TARGET = 0.85
HEAD_RETRAIN_FALSE_POSITIVE_RATE_TARGET = 0.25
THRESHOLD_CALIBRATION_CANDIDATES = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.45,
    0.46,
    0.47,
    0.48,
    0.49,
    0.50,
    0.51,
    0.52,
    0.53,
    0.54,
    0.55,
    0.56,
    0.57,
    0.58,
    0.59,
    0.90,
]


def zeros(length):
    return [0.0 for _ in range(length)]


def zeros_matrix(rows, columns):
    return [[0.0 for _ in range(columns)] for _ in range(rows)]


def random_matrix(rows, columns, random_generator, limit):
    return [
        [random_generator.uniform(-limit, limit) for _ in range(columns)]
        for _ in range(rows)
    ]


def random_vector(length, random_generator, limit):
    return [random_generator.uniform(-limit, limit) for _ in range(length)]


def dot(left, right):
    total = 0.0
    for index in range(len(left)):
        total = total + left[index] * right[index]
    return total


def softmax(logits):
    largest = max(logits)
    exps = [math.exp(value - largest) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def sigmoid(value):
    if value <= -60.0:
        return 0.0
    if value >= 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-value))


def matrix_multiply(left, right):
    if not left:
        return []
    rows = len(left)
    shared = len(left[0])
    columns = len(right[0])
    output = zeros_matrix(rows, columns)

    for row in range(rows):
        for column in range(columns):
            total = 0.0
            for inner in range(shared):
                total = total + left[row][inner] * right[inner][column]
            output[row][column] = total

    return output


def add_bias(matrix, bias):
    output = []
    for row in matrix:
        output.append([row[index] + bias[index] for index in range(len(bias))])
    return output


def relu_matrix(matrix):
    output = []
    for row in matrix:
        output.append([value if value > 0.0 else 0.0 for value in row])
    return output


def average_rows(matrix, dimension):
    if not matrix:
        return zeros(dimension)
    output = zeros(dimension)
    for row in matrix:
        for index in range(dimension):
            output[index] = output[index] + row[index]
    count = len(matrix)
    return [value / count for value in output]


def argmax(values):
    best_index = 0
    for index in range(1, len(values)):
        if values[index] > values[best_index]:
            best_index = index
    return best_index


def one_hot(label, labels):
    return [1.0 if label == item else 0.0 for item in labels]


def multi_hot(items, labels):
    item_set = set(items or [])
    return [1.0 if label in item_set else 0.0 for label in labels]


def category_loss(probabilities, target):
    total = 0.0
    for truth, probability in zip(target, probabilities):
        total = total - truth * math.log(probability + EPSILON)
    return total


def price_loss(prediction, target):
    diff = prediction - target
    return diff * diff


def binary_cross_entropy(probabilities, targets):
    total = 0.0
    for probability, target in zip(probabilities, targets):
        clipped = min(max(probability, EPSILON), 1.0 - EPSILON)
        total = total - (
            target * math.log(clipped)
            + (1.0 - target) * math.log(1.0 - clipped)
        )
    if not probabilities:
        return 0.0
    return total / len(probabilities)


def smoothed_target(target):
    if target >= 0.5:
        return LABEL_SMOOTHING_POSITIVE
    return LABEL_SMOOTHING_NEGATIVE


def smoothed_binary_cross_entropy(probabilities, targets):
    total = 0.0
    for probability, target in zip(probabilities, targets):
        clipped = min(max(probability, EPSILON), 1.0 - EPSILON)
        smooth = smoothed_target(target)
        total = total - (
            smooth * math.log(clipped)
            + (1.0 - smooth) * math.log(1.0 - clipped)
        )
    if not probabilities:
        return 0.0
    return total / len(probabilities)


def weighted_smoothed_binary_cross_entropy(
    probabilities,
    targets,
    positive_weight,
    negative_weight,
):
    total = 0.0
    for probability, target in zip(probabilities, targets):
        clipped = min(max(probability, EPSILON), 1.0 - EPSILON)
        smooth = smoothed_target(target)
        weight = positive_weight if target >= 0.5 else negative_weight
        total = total - weight * (
            smooth * math.log(clipped)
            + (1.0 - smooth) * math.log(1.0 - clipped)
        )
    if not probabilities:
        return 0.0
    return total / len(probabilities)


def add_matrix_in_place(left, right):
    for row in range(len(left)):
        for column in range(len(left[row])):
            left[row][column] = left[row][column] + right[row][column]


def add_vector_in_place(left, right):
    for index in range(len(left)):
        left[index] = left[index] + right[index]


def scale_gradients(gradients, scale):
    for name, value in gradients.items():
        if isinstance(value[0], list):
            for row in range(len(value)):
                for column in range(len(value[row])):
                    value[row][column] = value[row][column] * scale
        else:
            for index in range(len(value)):
                value[index] = value[index] * scale


class TrainableQueryModel:
    """Embedding, attention, encoder, and four output heads."""

    def __init__(
        self,
        embedding_matrix,
        category_count,
        quality_count,
        negation_count,
        category_token_prior=None,
        category_prior_scale=1.0,
        hidden_dimension=32,
        seed=13,
    ):
        self.random_generator = random.Random(seed)
        self.embedding_matrix = copy.deepcopy(embedding_matrix)
        self.vocabulary_size = len(self.embedding_matrix)
        self.embedding_dimension = len(self.embedding_matrix[0])
        self.hidden_dimension = hidden_dimension
        self.category_token_prior = category_token_prior
        self.category_prior_scale = category_prior_scale

        d = self.embedding_dimension
        h = self.hidden_dimension
        scale = 1.0 / math.sqrt(d)
        head_scale = 1.0 / math.sqrt(d)

        self.Wq = random_matrix(d, d, self.random_generator, scale)
        self.Wk = random_matrix(d, d, self.random_generator, scale)
        self.Wv = random_matrix(d, d, self.random_generator, scale)
        self.W1 = random_matrix(d, h, self.random_generator, 1.0 / math.sqrt(d))
        self.b1 = zeros(h)
        self.W2 = random_matrix(h, d, self.random_generator, 1.0 / math.sqrt(h))
        self.b2 = zeros(d)

        self.W_category = random_matrix(d, category_count, self.random_generator, head_scale)
        self.b_category = zeros(category_count)
        self.W_price = random_matrix(d, 1, self.random_generator, head_scale)
        self.b_price = [0.0]
        self.W_quality = random_matrix(d, quality_count, self.random_generator, head_scale)
        self.b_quality = zeros(quality_count)
        self.W_negation = random_matrix(d, negation_count, self.random_generator, head_scale)
        self.b_negation = zeros(negation_count)

        self.velocities = self._zero_gradients()

    def _parameters(self):
        return {
            "embedding_matrix": self.embedding_matrix,
            "Wq": self.Wq,
            "Wk": self.Wk,
            "Wv": self.Wv,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "W_category": self.W_category,
            "b_category": self.b_category,
            "W_price": self.W_price,
            "b_price": self.b_price,
            "W_quality": self.W_quality,
            "b_quality": self.b_quality,
            "W_negation": self.W_negation,
            "b_negation": self.b_negation,
        }

    def _zero_gradients(self):
        gradients = {}
        for name, value in self._parameters().items():
            if isinstance(value[0], list):
                gradients[name] = zeros_matrix(len(value), len(value[0]))
            else:
                gradients[name] = zeros(len(value))
        return gradients

    def _uses_l2_regularization(self, name):
        return isinstance(self._parameters()[name][0], list)

    def forward(self, token_ids):
        d = self.embedding_dimension
        token_embeddings = []
        safe_token_ids = []
        for token_id in token_ids:
            if 0 <= token_id < self.vocabulary_size:
                safe_id = token_id
            else:
                safe_id = 0
            safe_token_ids.append(safe_id)
            token_embeddings.append(self.embedding_matrix[safe_id])

        Q = matrix_multiply(token_embeddings, self.Wq)
        K = matrix_multiply(token_embeddings, self.Wk)
        V = matrix_multiply(token_embeddings, self.Wv)

        scores = []
        attention_weights = []
        scale = math.sqrt(d)
        for query_index in range(len(token_embeddings)):
            score_row = []
            for key_index in range(len(token_embeddings)):
                score_row.append(dot(Q[query_index], K[key_index]) / scale)
            scores.append(score_row)
            attention_weights.append(softmax(score_row))

        attention_output = zeros_matrix(len(token_embeddings), d)
        for query_index in range(len(token_embeddings)):
            for value_index in range(len(token_embeddings)):
                weight = attention_weights[query_index][value_index]
                for dimension in range(d):
                    attention_output[query_index][dimension] = (
                        attention_output[query_index][dimension]
                        + weight * V[value_index][dimension]
                    )

        hidden_raw = add_bias(matrix_multiply(attention_output, self.W1), self.b1)
        hidden = relu_matrix(hidden_raw)
        feedforward_output = add_bias(matrix_multiply(hidden, self.W2), self.b2)
        query_vector = average_rows(feedforward_output, d)

        category_logits = self._linear(query_vector, self.W_category, self.b_category)
        if self.category_token_prior is not None and safe_token_ids:
            prior = zeros(len(category_logits))
            for token_id in safe_token_ids:
                token_prior = self.category_token_prior[token_id]
                for index in range(len(prior)):
                    prior[index] = prior[index] + token_prior[index]
            for index in range(len(prior)):
                category_logits[index] = (
                    category_logits[index]
                    + self.category_prior_scale * prior[index] / len(safe_token_ids)
                )
        price_prediction = self._linear(query_vector, self.W_price, self.b_price)[0]
        quality_logits = self._linear(query_vector, self.W_quality, self.b_quality)
        negation_logits = self._linear(query_vector, self.W_negation, self.b_negation)

        return {
            "token_ids": safe_token_ids,
            "X": token_embeddings,
            "Q": Q,
            "K": K,
            "V": V,
            "scores": scores,
            "attention_weights": attention_weights,
            "attention_output": attention_output,
            "hidden_raw": hidden_raw,
            "hidden": hidden,
            "feedforward_output": feedforward_output,
            "query_vector": query_vector,
            "category_logits": category_logits,
            "category_probabilities": softmax(category_logits),
            "price_prediction": price_prediction,
            "quality_logits": quality_logits,
            "quality_probabilities": [sigmoid(value) for value in quality_logits],
            "negation_logits": negation_logits,
            "negation_probabilities": [sigmoid(value) for value in negation_logits],
        }

    def _linear(self, input_vector, weights, bias):
        output = []
        for output_index in range(len(bias)):
            total = bias[output_index]
            for input_index in range(len(input_vector)):
                total = total + input_vector[input_index] * weights[input_index][output_index]
            output.append(total)
        return output

    def backward(
        self,
        cache,
        targets,
        head_only_loss=False,
        label_smoothing=False,
        negation_positive_weight=1.0,
        negation_negative_weight=1.0,
    ):
        gradients = self._zero_gradients()
        d = self.embedding_dimension
        token_count = len(cache["token_ids"])
        query_vector = cache["query_vector"]
        gradient_query_vector = zeros(d)

        # Head gradients: dL/dz is already derived in the module docstring.
        if not head_only_loss:
            category_grad = []
            for probability, target in zip(
                cache["category_probabilities"], targets["category"]
            ):
                category_grad.append(CATEGORY_LOSS_WEIGHT * (probability - target))
            add_vector_in_place(
                gradient_query_vector,
                self._backward_linear(
                    query_vector,
                    category_grad,
                    self.W_category,
                    gradients["W_category"],
                    gradients["b_category"],
                ),
            )

            price_grad = [
                PRICE_LOSS_WEIGHT
                * 2.0
                * (cache["price_prediction"] - targets["price"])
            ]
            add_vector_in_place(
                gradient_query_vector,
                self._backward_linear(
                    query_vector,
                    price_grad,
                    self.W_price,
                    gradients["W_price"],
                    gradients["b_price"],
                ),
            )

        quality_grad = []
        quality_scale = 1.0
        if cache["quality_probabilities"] and not label_smoothing:
            quality_scale = 1.0 / len(cache["quality_probabilities"])
        for probability, target in zip(
            cache["quality_probabilities"], targets["quality"]
        ):
            if label_smoothing:
                target = smoothed_target(target)
            quality_grad.append(
                QUALITY_LOSS_WEIGHT * quality_scale * (probability - target)
            )
        add_vector_in_place(
            gradient_query_vector,
            self._backward_linear(
                query_vector,
                quality_grad,
                self.W_quality,
                gradients["W_quality"],
                gradients["b_quality"],
            ),
        )

        negation_grad = []
        negation_scale = 1.0
        if cache["negation_probabilities"] and not label_smoothing:
            negation_scale = 1.0 / len(cache["negation_probabilities"])
        has_positive_negation = any(target >= 0.5 for target in targets["negation"])
        if (
            cache["negation_probabilities"]
            and label_smoothing
            and not has_positive_negation
        ):
            negation_scale = 1.0 / len(cache["negation_probabilities"])
        for probability, target in zip(
            cache["negation_probabilities"], targets["negation"]
        ):
            if has_positive_negation and target < 0.5:
                negation_grad.append(0.0)
                continue
            if label_smoothing:
                gradient_target = smoothed_target(target)
            else:
                gradient_target = target
            class_weight = (
                negation_positive_weight
                if target >= 0.5
                else negation_negative_weight
            )
            negation_grad.append(
                NEGATION_LOSS_WEIGHT
                * negation_scale
                * class_weight
                * (probability - gradient_target)
            )
        add_vector_in_place(
            gradient_query_vector,
            self._backward_linear(
                query_vector,
                negation_grad,
                self.W_negation,
                gradients["W_negation"],
                gradients["b_negation"],
            ),
        )

        if token_count == 0:
            return gradients

        gradient_feedforward = zeros_matrix(token_count, d)
        for row in range(token_count):
            for dimension in range(d):
                gradient_feedforward[row][dimension] = (
                    gradient_query_vector[dimension] / token_count
                )

        gradient_hidden = self._backward_matrix_linear(
            cache["hidden"],
            gradient_feedforward,
            self.W2,
            gradients["W2"],
            gradients["b2"],
        )

        gradient_hidden_raw = zeros_matrix(token_count, self.hidden_dimension)
        for row in range(token_count):
            for column in range(self.hidden_dimension):
                if cache["hidden_raw"][row][column] > 0.0:
                    gradient_hidden_raw[row][column] = gradient_hidden[row][column]

        gradient_attention_output = self._backward_matrix_linear(
            cache["attention_output"],
            gradient_hidden_raw,
            self.W1,
            gradients["W1"],
            gradients["b1"],
        )

        gradient_X_from_attention = self._backward_attention(cache, gradient_attention_output, gradients)
        for row, token_id in enumerate(cache["token_ids"]):
            for dimension in range(d):
                gradients["embedding_matrix"][token_id][dimension] = (
                    gradients["embedding_matrix"][token_id][dimension]
                    + gradient_X_from_attention[row][dimension]
                )

        return gradients

    def backward_retrainable_heads(
        self,
        cache,
        targets,
        label_smoothing=False,
        negation_positive_weight=1.0,
        negation_negative_weight=1.0,
    ):
        gradients = self._zero_gradients()
        query_vector = cache["query_vector"]

        quality_grad = []
        quality_scale = 1.0
        if cache["quality_probabilities"] and not label_smoothing:
            quality_scale = 1.0 / len(cache["quality_probabilities"])
        for probability, target in zip(
            cache["quality_probabilities"], targets["quality"]
        ):
            if label_smoothing:
                target = smoothed_target(target)
            quality_grad.append(
                QUALITY_LOSS_WEIGHT * quality_scale * (probability - target)
            )
        self._backward_linear(
            query_vector,
            quality_grad,
            self.W_quality,
            gradients["W_quality"],
            gradients["b_quality"],
        )

        negation_grad = []
        negation_scale = 1.0
        if cache["negation_probabilities"] and not label_smoothing:
            negation_scale = 1.0 / len(cache["negation_probabilities"])
        has_positive_negation = any(target >= 0.5 for target in targets["negation"])
        if (
            cache["negation_probabilities"]
            and label_smoothing
            and not has_positive_negation
        ):
            negation_scale = 1.0 / len(cache["negation_probabilities"])
        for probability, target in zip(
            cache["negation_probabilities"], targets["negation"]
        ):
            if has_positive_negation and target < 0.5:
                negation_grad.append(0.0)
                continue
            if label_smoothing:
                gradient_target = smoothed_target(target)
            else:
                gradient_target = target
            class_weight = (
                negation_positive_weight
                if target >= 0.5
                else negation_negative_weight
            )
            negation_grad.append(
                NEGATION_LOSS_WEIGHT
                * negation_scale
                * class_weight
                * (probability - gradient_target)
            )
        self._backward_linear(
            query_vector,
            negation_grad,
            self.W_negation,
            gradients["W_negation"],
            gradients["b_negation"],
        )

        return gradients

    def _backward_linear(self, input_vector, gradient_output, weights, gradient_weights, gradient_bias):
        gradient_input = zeros(len(input_vector))
        for input_index in range(len(input_vector)):
            for output_index in range(len(gradient_output)):
                gradient_input[input_index] = (
                    gradient_input[input_index]
                    + gradient_output[output_index] * weights[input_index][output_index]
                )
                gradient_weights[input_index][output_index] = (
                    gradient_weights[input_index][output_index]
                    + input_vector[input_index] * gradient_output[output_index]
                )
        for output_index in range(len(gradient_output)):
            gradient_bias[output_index] = gradient_bias[output_index] + gradient_output[output_index]
        return gradient_input

    def _backward_matrix_linear(self, input_matrix, gradient_output, weights, gradient_weights, gradient_bias):
        rows = len(input_matrix)
        input_dimension = len(weights)
        output_dimension = len(weights[0])
        gradient_input = zeros_matrix(rows, input_dimension)

        for row in range(rows):
            for input_index in range(input_dimension):
                for output_index in range(output_dimension):
                    gradient_input[row][input_index] = (
                        gradient_input[row][input_index]
                        + gradient_output[row][output_index] * weights[input_index][output_index]
                    )
                    gradient_weights[input_index][output_index] = (
                        gradient_weights[input_index][output_index]
                        + input_matrix[row][input_index] * gradient_output[row][output_index]
                    )
            for output_index in range(output_dimension):
                gradient_bias[output_index] = (
                    gradient_bias[output_index] + gradient_output[row][output_index]
                )

        return gradient_input

    def _backward_attention(self, cache, gradient_attention_output, gradients):
        token_count = len(cache["token_ids"])
        d = self.embedding_dimension
        scale = math.sqrt(d)
        A = cache["attention_weights"]
        Q = cache["Q"]
        K = cache["K"]
        V = cache["V"]
        X = cache["X"]

        gradient_A = zeros_matrix(token_count, token_count)
        gradient_V = zeros_matrix(token_count, d)

        for query_index in range(token_count):
            for value_index in range(token_count):
                total = 0.0
                for dimension in range(d):
                    total = total + (
                        gradient_attention_output[query_index][dimension]
                        * V[value_index][dimension]
                    )
                    gradient_V[value_index][dimension] = (
                        gradient_V[value_index][dimension]
                        + A[query_index][value_index]
                        * gradient_attention_output[query_index][dimension]
                    )
                gradient_A[query_index][value_index] = total

        gradient_scores = zeros_matrix(token_count, token_count)
        for row in range(token_count):
            weighted_sum = 0.0
            for column in range(token_count):
                weighted_sum = weighted_sum + gradient_A[row][column] * A[row][column]
            for column in range(token_count):
                gradient_scores[row][column] = (
                    A[row][column] * (gradient_A[row][column] - weighted_sum)
                )

        gradient_Q = zeros_matrix(token_count, d)
        gradient_K = zeros_matrix(token_count, d)
        for query_index in range(token_count):
            for key_index in range(token_count):
                score_grad = gradient_scores[query_index][key_index] / scale
                for dimension in range(d):
                    gradient_Q[query_index][dimension] = (
                        gradient_Q[query_index][dimension]
                        + score_grad * K[key_index][dimension]
                    )
                    gradient_K[key_index][dimension] = (
                        gradient_K[key_index][dimension]
                        + score_grad * Q[query_index][dimension]
                    )

        gradient_X = zeros_matrix(token_count, d)
        self._backward_projection(X, gradient_Q, self.Wq, gradients["Wq"], gradient_X)
        self._backward_projection(X, gradient_K, self.Wk, gradients["Wk"], gradient_X)
        self._backward_projection(X, gradient_V, self.Wv, gradients["Wv"], gradient_X)
        return gradient_X

    def _backward_projection(self, X, gradient_projected, weights, gradient_weights, gradient_X):
        rows = len(X)
        d = self.embedding_dimension
        for row in range(rows):
            for input_index in range(d):
                for output_index in range(d):
                    gradient_weights[input_index][output_index] = (
                        gradient_weights[input_index][output_index]
                        + X[row][input_index] * gradient_projected[row][output_index]
                    )
                    gradient_X[row][input_index] = (
                        gradient_X[row][input_index]
                        + gradient_projected[row][output_index] * weights[input_index][output_index]
                    )

    def apply_gradients(self, gradients, learning_rate, trainable_names=None):
        parameters = self._parameters()
        for name, parameter in parameters.items():
            if trainable_names is not None and name not in trainable_names:
                continue
            velocity = self.velocities[name]
            gradient = gradients[name]
            if isinstance(parameter[0], list):
                regularize_parameter = self._uses_l2_regularization(name)
                for row in range(len(parameter)):
                    for column in range(len(parameter[row])):
                        regularized_gradient = gradient[row][column]
                        if regularize_parameter:
                            regularized_gradient = (
                                regularized_gradient
                                + L2_REGULARIZATION * parameter[row][column]
                            )
                        velocity[row][column] = (
                            MOMENTUM * velocity[row][column]
                            + learning_rate * regularized_gradient
                        )
                        parameter[row][column] = parameter[row][column] - velocity[row][column]
            else:
                for index in range(len(parameter)):
                    velocity[index] = (
                        MOMENTUM * velocity[index] + learning_rate * gradient[index]
                    )
                    parameter[index] = parameter[index] - velocity[index]

    def state_dict(self):
        return copy.deepcopy(self._parameters())

    def load_state_dict(self, state):
        for name, value in state.items():
            setattr(self, name, copy.deepcopy(value))
        self.vocabulary_size = len(self.embedding_matrix)
        self.embedding_dimension = len(self.embedding_matrix[0])
        self.hidden_dimension = len(self.b1)


class Trainer:
    """Train and evaluate the four-head query model."""

    def __init__(
        self,
        tokenizer=None,
        embedding_matrix=None,
        training_path=None,
        validation_path=None,
        vocabulary_path=None,
        learning_rate=0.001,
        epochs=100,
        batch_size=16,
        hidden_dimension=32,
        seed=29,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.hidden_dimension = hidden_dimension
        self.seed = seed
        self.random_generator = random.Random(seed)

        data_dir = os.path.join(PROJECT_ROOT, "data")
        self.training_path = training_path or os.path.join(data_dir, "training_queries.json")
        self.validation_path = validation_path or os.path.join(data_dir, "validation_queries.json")
        self.vocabulary_path = vocabulary_path or os.path.join(data_dir, "vocabulary.json")
        self.best_weights_path = os.path.join(data_dir, "best_weights.json")
        self.best_weights_v2_path = os.path.join(data_dir, "best_weights_v2.json")
        self.checkpoint_latest_path = os.path.join(data_dir, "checkpoint_latest.json")
        self.checkpoint_prev1_path = os.path.join(data_dir, "checkpoint_prev1.json")
        self.checkpoint_prev2_path = os.path.join(data_dir, "checkpoint_prev2.json")

        self.raw_training_data = self._load_json(self.training_path)
        self.raw_validation_data = self._load_json(self.validation_path)

        self.tokenizer, self.embedding_matrix = self._build_tokenizer_and_embeddings(
            tokenizer,
            embedding_matrix,
        )
        self.categories = self._sorted_labels("category")
        self.quality_vocabulary = self._sorted_multi_labels("quality_signals")
        self.negation_vocabulary = self._sorted_multi_labels("negations")

        self.training_data = self._vectorize_dataset(self.raw_training_data)
        self.validation_data = self._vectorize_dataset(self.raw_validation_data)
        self.category_token_prior = self._build_category_token_prior()

        self.model = TrainableQueryModel(
            self.embedding_matrix,
            len(self.categories),
            len(self.quality_vocabulary),
            len(self.negation_vocabulary),
            category_token_prior=self.category_token_prior,
            category_prior_scale=4.0,
            hidden_dimension=hidden_dimension,
            seed=seed + 1,
        )

        self.best_state = None
        self.best_epoch = 0
        self.best_validation_loss = None
        self.best_intent_match = None
        self.best_intent_metrics = None
        self.initial_validation_stats = self.evaluate(self.validation_data)

    def _load_json(self, path):
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def _build_tokenizer_and_embeddings(self, tokenizer, embedding_matrix):
        if tokenizer is not None and embedding_matrix is not None:
            return tokenizer, embedding_matrix

        vocabulary = self._load_json(self.vocabulary_path)
        token_to_id = {"<UNK>": 0}
        vectors_by_id = {0: zeros(64)}

        for token, info in vocabulary.items():
            token_id = int(info["id"]) + 1
            token_to_id[token] = token_id
            vectors_by_id[token_id] = self._normalize_embedding(info["embedding"])

        max_id = max(vectors_by_id)
        matrix = []
        for token_id in range(max_id + 1):
            matrix.append(vectors_by_id.get(token_id, zeros(64)))

        built_tokenizer = tokenizer or SearchTokenizer()
        built_tokenizer.token_to_id = dict(token_to_id)
        built_tokenizer.id_to_token = {
            token_id: token for token, token_id in token_to_id.items()
        }

        return built_tokenizer, embedding_matrix or matrix

    def _normalize_embedding(self, vector):
        length = math.sqrt(sum(value * value for value in vector))
        if length == 0.0:
            return list(vector)
        return [value / length for value in vector]

    def _sorted_labels(self, field):
        labels = {}
        for item in self.raw_training_data + self.raw_validation_data:
            value = item.get(field)
            if value not in labels:
                labels[value] = len(labels)
        return sorted(labels.keys(), key=lambda label: labels[label])

    def _sorted_multi_labels(self, field):
        labels = {}
        for item in self.raw_training_data + self.raw_validation_data:
            for value in item.get(field) or []:
                if value not in labels:
                    labels[value] = len(labels)
        return sorted(labels.keys(), key=lambda label: labels[label])

    def _vectorize_dataset(self, raw_data):
        dataset = []
        for item in raw_data:
            price_max = item.get("price_max")
            if price_max is None:
                normalized_price = 0.0
            else:
                normalized_price = float(price_max) / PRICE_NORMALIZER

            dataset.append(
                {
                    "query": item["query"],
                    "token_ids": self.tokenizer.encode(item["query"]),
                    "targets": {
                        "category": one_hot(item["category"], self.categories),
                        "price": normalized_price,
                        "quality": multi_hot(
                            item.get("quality_signals") or [],
                            self.quality_vocabulary,
                        ),
                        "negation": multi_hot(
                            item.get("negations") or [],
                            self.negation_vocabulary,
                        ),
                    },
                    "category": item["category"],
                }
            )
        return dataset

    def _build_category_token_prior(self):
        category_count = len(self.categories)
        counts = zeros_matrix(len(self.embedding_matrix), category_count)

        for example in self.training_data:
            category_index = self.categories.index(example["category"])
            seen_token_ids = set(example["token_ids"])
            for token_id in seen_token_ids:
                counts[token_id][category_index] = counts[token_id][category_index] + 1.0

        prior = zeros_matrix(len(self.embedding_matrix), category_count)
        smoothing = 0.5
        for token_id in range(len(counts)):
            total = sum(counts[token_id]) + smoothing * category_count
            for category_index in range(category_count):
                probability = (counts[token_id][category_index] + smoothing) / total
                prior[token_id][category_index] = math.log(probability * category_count)

        return prior

    def forward(self, query):
        token_ids = self.tokenizer.encode(query)
        return self.model.forward(token_ids)

    def compute_loss(self, prediction, targets):
        cat = category_loss(prediction["category_probabilities"], targets["category"])
        price = price_loss(prediction["price_prediction"], targets["price"])
        quality = binary_cross_entropy(
            prediction["quality_probabilities"], targets["quality"]
        )
        negation = binary_cross_entropy(
            prediction["negation_probabilities"], targets["negation"]
        )
        total = (
            CATEGORY_LOSS_WEIGHT * cat
            + PRICE_LOSS_WEIGHT * price
            + QUALITY_LOSS_WEIGHT * quality
            + NEGATION_LOSS_WEIGHT * negation
        )
        return total, {
            "category": cat,
            "price": price,
            "quality": quality,
            "negation": negation,
        }

    def compute_head_retraining_loss(self, prediction, targets):
        quality = smoothed_binary_cross_entropy(
            prediction["quality_probabilities"], targets["quality"]
        )
        negation = weighted_smoothed_binary_cross_entropy(
            prediction["negation_probabilities"],
            targets["negation"],
            NEGATION_POSITIVE_CLASS_WEIGHT,
            NEGATION_NEGATIVE_CLASS_WEIGHT,
        )
        total = QUALITY_LOSS_WEIGHT * quality + NEGATION_LOSS_WEIGHT * negation
        return total, {
            "quality": quality,
            "negation": negation,
        }

    def load_existing_best_weights(self):
        payload = self._load_json(self.best_weights_path)
        self.categories = list(payload["categories"])
        self.quality_vocabulary = list(payload["quality_vocabulary"])
        self.negation_vocabulary = list(payload["negation_vocabulary"])
        self.category_token_prior = payload["category_token_prior"]
        self.training_data = self._vectorize_dataset(self.raw_training_data)
        self.validation_data = self._vectorize_dataset(self.raw_validation_data)

        self.model = TrainableQueryModel(
            self.embedding_matrix,
            len(self.categories),
            len(self.quality_vocabulary),
            len(self.negation_vocabulary),
            category_token_prior=self.category_token_prior,
            category_prior_scale=4.0,
            hidden_dimension=self.hidden_dimension,
            seed=self.seed + 1,
        )
        self.model.load_state_dict(payload["weights"])
        self.model.category_token_prior = self.category_token_prior
        self.model.velocities = self.model._zero_gradients()
        return payload

    def evaluate_negation_metrics(self, dataset, threshold=0.50):
        true_positive = 0
        false_positive = 0
        false_negative = 0
        true_negative = 0

        for example in dataset:
            prediction = self.model.forward(example["token_ids"])
            for probability, target in zip(
                prediction["negation_probabilities"],
                example["targets"]["negation"],
            ):
                predicted_positive = probability >= threshold
                actual_positive = target >= 0.5
                if actual_positive and predicted_positive:
                    true_positive = true_positive + 1
                elif not actual_positive and predicted_positive:
                    false_positive = false_positive + 1
                elif actual_positive and not predicted_positive:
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
        }

    def threshold_calibration_rows(self, dataset):
        rows = []
        for threshold in THRESHOLD_CALIBRATION_CANDIDATES:
            metrics = self.evaluate_negation_metrics(dataset, threshold=threshold)
            rows.append(
                {
                    "threshold": threshold,
                    "recall": metrics["recall"],
                    "false_positive_rate": metrics["false_positive_rate"],
                    "score": metrics["recall"] - metrics["false_positive_rate"],
                }
            )
        return rows

    def print_threshold_calibration_table(self, dataset):
        print()
        print("Negation threshold calibration after retraining")
        print("threshold  recall  false_positive_rate  recall_minus_fpr")
        for row in self.threshold_calibration_rows(dataset):
            print(
                f"{row['threshold']:.2f}".ljust(10)
                + f"{row['recall'] * 100.0:6.1f}%  "
                + f"{row['false_positive_rate'] * 100.0:18.1f}%  "
                + f"{row['score']:.3f}"
            )

    def save_head_retrained_weights(self, epoch, validation_loss, source_payload):
        payload = {
            "best_epoch": epoch,
            "best_validation_loss": validation_loss,
            "source_weights_path": self.best_weights_path,
            "source_best_epoch": source_payload.get("best_epoch"),
            "source_best_validation_loss": source_payload.get("best_validation_loss"),
            "head_retraining": {
                "trainable_weights": sorted(HEAD_RETRAIN_TRAINABLE_NAMES),
                "frozen_weights": sorted(
                    set(self.model._parameters()) - HEAD_RETRAIN_TRAINABLE_NAMES
                ),
                "epochs": HEAD_RETRAIN_EPOCHS,
                "learning_rate": HEAD_RETRAIN_LEARNING_RATE,
                "dataset": "training_queries + validation_queries",
                "label_smoothing_negative": LABEL_SMOOTHING_NEGATIVE,
                "label_smoothing_positive": LABEL_SMOOTHING_POSITIVE,
                "negation_positive_class_weight": NEGATION_POSITIVE_CLASS_WEIGHT,
                "negation_negative_class_weight": NEGATION_NEGATIVE_CLASS_WEIGHT,
            },
            "categories": self.categories,
            "quality_vocabulary": self.quality_vocabulary,
            "negation_vocabulary": self.negation_vocabulary,
            "category_token_prior": self.category_token_prior,
            "weights": self.model.state_dict(),
        }
        with open(self.best_weights_v2_path, "w", encoding="utf-8") as file:
            json.dump(payload, file)

    def retrain_heads(self):
        source_payload = self.load_existing_best_weights()
        self.learning_rate = HEAD_RETRAIN_LEARNING_RATE
        self.epochs = HEAD_RETRAIN_EPOCHS

        print_head_retraining_explanation()
        print(f"Loaded source weights from {self.best_weights_path}")
        print(
            "Frozen weights: "
            + ", ".join(
                sorted(set(self.model._parameters()) - HEAD_RETRAIN_TRAINABLE_NAMES)
            )
        )
        print(
            "Trainable weights: "
            + ", ".join(sorted(HEAD_RETRAIN_TRAINABLE_NAMES))
        )

        final_validation_loss = None
        final_epoch = 0
        head_retraining_data = self.training_data + self.validation_data
        for epoch in range(1, HEAD_RETRAIN_EPOCHS + 1):
            self.random_generator.shuffle(head_retraining_data)

            for start in range(0, len(head_retraining_data), self.batch_size):
                batch = head_retraining_data[start : start + self.batch_size]
                batch_gradients = self.model._zero_gradients()

                for example in batch:
                    prediction = self.model.forward(example["token_ids"])
                    gradients = self.model.backward_retrainable_heads(
                        prediction,
                        example["targets"],
                        label_smoothing=True,
                        negation_positive_weight=NEGATION_POSITIVE_CLASS_WEIGHT,
                        negation_negative_weight=NEGATION_NEGATIVE_CLASS_WEIGHT,
                    )
                    for name in batch_gradients:
                        if isinstance(batch_gradients[name][0], list):
                            add_matrix_in_place(batch_gradients[name], gradients[name])
                        else:
                            add_vector_in_place(batch_gradients[name], gradients[name])

                self.model.apply_gradients(
                    batch_gradients,
                    HEAD_RETRAIN_LEARNING_RATE,
                    trainable_names=HEAD_RETRAIN_TRAINABLE_NAMES,
                )

            validation_loss = 0.0
            for example in self.validation_data:
                prediction = self.model.forward(example["token_ids"])
                loss, _parts = self.compute_head_retraining_loss(
                    prediction,
                    example["targets"],
                )
                validation_loss = validation_loss + loss
            final_validation_loss = validation_loss / len(self.validation_data)
            final_epoch = epoch
            metrics = self.evaluate_negation_metrics(self.validation_data, threshold=0.50)
            print(
                "epoch "
                f"{epoch:3d} lr={HEAD_RETRAIN_LEARNING_RATE:.6f} "
                f"val_head_loss={final_validation_loss:.4f} "
                f"negation_recall={metrics['recall']:.3f} "
                f"negation_false_positive_rate={metrics['false_positive_rate']:.3f}"
            )

            if (
                metrics["recall"] > HEAD_RETRAIN_RECALL_TARGET
                and metrics["false_positive_rate"]
                < HEAD_RETRAIN_FALSE_POSITIVE_RATE_TARGET
            ):
                print(
                    "Stopping early: negation recall is above "
                    f"{HEAD_RETRAIN_RECALL_TARGET:.0%} and false positive rate is below "
                    f"{HEAD_RETRAIN_FALSE_POSITIVE_RATE_TARGET:.0%}."
                )
                break

        self.save_head_retrained_weights(
            final_epoch,
            final_validation_loss,
            source_payload,
        )
        print(f"Saved retrained weights to {self.best_weights_v2_path}")
        self.print_threshold_calibration_table(self.validation_data)
        return self.evaluate_negation_metrics(self.validation_data, threshold=0.50)

    def train(self):
        patience = EARLY_STOPPING_PATIENCE
        epochs_without_improvement = 0
        best_category_stats = None
        best_intent_for_early_stopping = None
        current_learning_rate = self.learning_rate

        print_gradient_derivations()
        self._print_hyperparameters()
        print(
            "Initial validation category accuracy: "
            f"{self.initial_validation_stats['category_accuracy']:.3f}"
        )

        final_train_loss = None
        final_validation_loss = None

        for epoch in range(1, self.epochs + 1):
            if epoch > 1 and (epoch - 1) % LR_DECAY_INTERVAL == 0:
                current_learning_rate = current_learning_rate * LR_DECAY_FACTOR

            self.random_generator.shuffle(self.training_data)
            total_train_loss = 0.0
            seen = 0

            for start in range(0, len(self.training_data), self.batch_size):
                batch = self.training_data[start : start + self.batch_size]
                batch_gradients = self.model._zero_gradients()
                batch_loss = 0.0

                for example in batch:
                    prediction = self.model.forward(example["token_ids"])
                    loss, _parts = self.compute_loss(prediction, example["targets"])
                    gradients = self.model.backward(prediction, example["targets"])
                    for name in batch_gradients:
                        if isinstance(batch_gradients[name][0], list):
                            add_matrix_in_place(batch_gradients[name], gradients[name])
                        else:
                            add_vector_in_place(batch_gradients[name], gradients[name])
                    batch_loss = batch_loss + loss

                scale_gradients(batch_gradients, 1.0 / len(batch))
                self.model.apply_gradients(batch_gradients, current_learning_rate)
                total_train_loss = total_train_loss + batch_loss
                seen = seen + len(batch)

            train_stats = self.evaluate(self.training_data)
            validation_stats = self.evaluate(self.validation_data)
            final_train_loss = train_stats["loss"]
            final_validation_loss = validation_stats["loss"]

            improved_intent = (
                best_intent_for_early_stopping is None
                or validation_stats["intent_match"] > best_intent_for_early_stopping
            )
            if improved_intent:
                best_intent_for_early_stopping = validation_stats["intent_match"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement = epochs_without_improvement + 1

            current_state = self.model.state_dict()
            self.save_latest_checkpoint(epoch, validation_stats, current_state)

            improved_checkpoint = (
                self.best_intent_match is None
                or validation_stats["intent_match"] > self.best_intent_match
            )
            if improved_checkpoint:
                self.best_validation_loss = validation_stats["loss"]
                self.best_intent_match = validation_stats["intent_match"]
                self.best_intent_metrics = {
                    "category_accuracy": validation_stats["category_accuracy"],
                    "constraint_accuracy": validation_stats["constraint_accuracy"],
                    "negation_recall": validation_stats["negation_recall"],
                    "negation_false_positive_rate": validation_stats[
                        "negation_false_positive_rate"
                    ],
                    "quality_f1": validation_stats["quality_f1"],
                }
                self.best_epoch = epoch
                self.best_state = current_state
                best_category_stats = validation_stats["per_category_accuracy"]
                self.save_best_weights()

            print(
                "epoch "
                f"{epoch:3d} lr={current_learning_rate:.6f} "
                f"train_loss={train_stats['loss']:.4f} "
                f"val_loss={validation_stats['loss']:.4f} "
                f"intent_match={validation_stats['intent_match']:.3f} "
                f"category_accuracy={validation_stats['category_accuracy']:.3f} "
                f"constraint_accuracy={validation_stats['constraint_accuracy']:.3f} "
                f"negation_recall={validation_stats['negation_recall']:.3f} "
                f"negation_false_positive_rate={validation_stats['negation_false_positive_rate']:.3f} "
                f"quality_f1={validation_stats['quality_f1']:.3f} "
                f"checkpoint={'saved' if improved_checkpoint else 'not_saved'}"
            )

            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping at epoch {epoch}; validation intent match did not "
                    f"improve for {patience} epochs."
                )
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        final_stats = self.evaluate(self.validation_data)
        if best_category_stats is None:
            best_category_stats = final_stats["per_category_accuracy"]
        self._print_final_report(
            final_train_loss,
            final_validation_loss,
            final_stats,
            best_category_stats,
        )
        return final_stats

    def evaluate(self, dataset):
        total_loss = 0.0
        correct = 0
        price_constraint_correct = 0
        quality_true_positive = 0
        quality_false_positive = 0
        quality_false_negative = 0
        negation_true_positive = 0
        negation_false_positive = 0
        negation_false_negative = 0
        negation_true_negative = 0
        per_category_total = {category: 0 for category in self.categories}
        per_category_correct = {category: 0 for category in self.categories}

        for example in dataset:
            prediction = self.model.forward(example["token_ids"])
            loss, _parts = self.compute_loss(prediction, example["targets"])
            total_loss = total_loss + loss
            predicted_category = self.categories[argmax(prediction["category_probabilities"])]
            actual_category = example["category"]
            per_category_total[actual_category] = per_category_total[actual_category] + 1
            if predicted_category == actual_category:
                correct = correct + 1
                per_category_correct[actual_category] = (
                    per_category_correct[actual_category] + 1
                )
            if self._price_constraint_matches(prediction, example["targets"]["price"]):
                price_constraint_correct = price_constraint_correct + 1

            quality_counts = self._multilabel_counts(
                prediction["quality_probabilities"],
                example["targets"]["quality"],
                QUALITY_INTENT_THRESHOLD,
            )
            quality_true_positive = quality_true_positive + quality_counts["true_positive"]
            quality_false_positive = quality_false_positive + quality_counts["false_positive"]
            quality_false_negative = quality_false_negative + quality_counts["false_negative"]

            negation_counts = self._multilabel_counts(
                prediction["negation_probabilities"],
                example["targets"]["negation"],
                NEGATION_INTENT_THRESHOLD,
            )
            negation_true_positive = negation_true_positive + negation_counts["true_positive"]
            negation_false_positive = negation_false_positive + negation_counts["false_positive"]
            negation_false_negative = negation_false_negative + negation_counts["false_negative"]
            negation_true_negative = negation_true_negative + negation_counts["true_negative"]

        per_category_accuracy = {}
        for category in self.categories:
            total = per_category_total[category]
            if total == 0:
                per_category_accuracy[category] = 0.0
            else:
                per_category_accuracy[category] = per_category_correct[category] / total

        category_accuracy = correct / len(dataset)
        constraint_accuracy = price_constraint_correct / len(dataset)
        quality_f1 = self._f1_score(
            quality_true_positive,
            quality_false_positive,
            quality_false_negative,
        )
        negation_recall = self._recall(
            negation_true_positive,
            negation_false_negative,
        )
        negation_false_positive_rate = self._false_positive_rate(
            negation_false_positive,
            negation_true_negative,
        )
        intent_match = self._intent_match_score(
            category_accuracy,
            constraint_accuracy,
            negation_recall,
            negation_false_positive_rate,
            quality_f1,
        )

        return {
            "loss": total_loss / len(dataset),
            "category_accuracy": category_accuracy,
            "constraint_accuracy": constraint_accuracy,
            "negation_recall": negation_recall,
            "negation_false_positive_rate": negation_false_positive_rate,
            "quality_f1": quality_f1,
            "intent_match": intent_match,
            "per_category_accuracy": per_category_accuracy,
        }

    def _price_constraint_matches(self, prediction, target_price):
        predicted_price = prediction["price_prediction"] * PRICE_NORMALIZER
        expected_price = target_price * PRICE_NORMALIZER
        if expected_price == 0.0:
            return abs(predicted_price) <= PRICE_NO_CONSTRAINT_TOLERANCE
        return abs(predicted_price - expected_price) <= PRICE_CONSTRAINT_TOLERANCE

    def _multilabel_counts(self, probabilities, targets, threshold):
        true_positive = 0
        false_positive = 0
        false_negative = 0
        true_negative = 0

        for probability, target in zip(probabilities, targets):
            predicted_positive = probability >= threshold
            actual_positive = target >= 0.5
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

    def _f1_score(self, true_positive, false_positive, false_negative):
        denominator = 2 * true_positive + false_positive + false_negative
        if denominator == 0:
            return 1.0
        return (2 * true_positive) / denominator

    def _recall(self, true_positive, false_negative):
        denominator = true_positive + false_negative
        if denominator == 0:
            return 1.0
        return true_positive / denominator

    def _false_positive_rate(self, false_positive, true_negative):
        denominator = false_positive + true_negative
        if denominator == 0:
            return 0.0
        return false_positive / denominator

    def _intent_match_score(
        self,
        category_accuracy,
        constraint_accuracy,
        negation_recall,
        negation_false_positive_rate,
        quality_f1,
    ):
        return (
            INTENT_CATEGORY_WEIGHT * category_accuracy
            + INTENT_CONSTRAINT_WEIGHT * constraint_accuracy
            + INTENT_NEGATION_WEIGHT
            * negation_recall
            * (1.0 - negation_false_positive_rate)
            + INTENT_QUALITY_WEIGHT * quality_f1
        )

    def _checkpoint_payload(self, epoch, validation_stats, state):
        payload = {
            "epoch": epoch,
            "validation_loss": validation_stats["loss"],
            "intent_match": validation_stats["intent_match"],
            "intent_metrics": {
                "category_accuracy": validation_stats["category_accuracy"],
                "constraint_accuracy": validation_stats["constraint_accuracy"],
                "negation_recall": validation_stats["negation_recall"],
                "negation_false_positive_rate": validation_stats[
                    "negation_false_positive_rate"
                ],
                "quality_f1": validation_stats["quality_f1"],
            },
            "categories": self.categories,
            "quality_vocabulary": self.quality_vocabulary,
            "negation_vocabulary": self.negation_vocabulary,
            "category_token_prior": self.category_token_prior,
            "weights": state,
        }
        return payload

    def save_latest_checkpoint(self, epoch, validation_stats, state):
        if os.path.exists(self.checkpoint_prev1_path):
            os.replace(self.checkpoint_prev1_path, self.checkpoint_prev2_path)
        if os.path.exists(self.checkpoint_latest_path):
            os.replace(self.checkpoint_latest_path, self.checkpoint_prev1_path)

        payload = self._checkpoint_payload(epoch, validation_stats, state)
        with open(self.checkpoint_latest_path, "w", encoding="utf-8") as file:
            json.dump(payload, file)

    def save_best_weights(self):
        payload = self._checkpoint_payload(
            self.best_epoch,
            {
                "loss": self.best_validation_loss,
                "intent_match": self.best_intent_match,
                "category_accuracy": self.best_intent_metrics["category_accuracy"],
                "constraint_accuracy": self.best_intent_metrics["constraint_accuracy"],
                "negation_recall": self.best_intent_metrics["negation_recall"],
                "negation_false_positive_rate": self.best_intent_metrics[
                    "negation_false_positive_rate"
                ],
                "quality_f1": self.best_intent_metrics["quality_f1"],
            },
            self.best_state,
        )
        payload["best_epoch"] = self.best_epoch
        payload["best_validation_loss"] = self.best_validation_loss
        payload["best_intent_match"] = self.best_intent_match
        with open(self.best_weights_path, "w", encoding="utf-8") as file:
            json.dump(payload, file)

    def _print_hyperparameters(self):
        print("Hyperparameters")
        print(f"  learning_rate={self.learning_rate}: step size for gradient descent.")
        print("    Smaller steps reduce the chance of jumping over good low-loss solutions.")
        print(
            f"  learning_rate_decay: every {LR_DECAY_INTERVAL} epochs multiply by "
            f"{LR_DECAY_FACTOR}, using larger early moves and finer later moves."
        )
        print(f"  epochs={self.epochs}: maximum full passes over the training set.")
        print(
            f"  batch_size={self.batch_size}: more updates per epoch on the small "
            "training set, with mini-batches still averaging examples."
        )
        print(f"  momentum={MOMENTUM}: smooths noisy mini-batch gradients.")
        print(
            f"  l2_regularization={L2_REGULARIZATION}: applies gradient + lambda * "
            "weight to all weight matrices, penalizing large weights."
        )
        print(f"  price_normalizer={PRICE_NORMALIZER}: keeps price targets near 0-1.")
        print(f"  hidden_dimension={self.hidden_dimension}: compact feedforward layer size.")
        print("  category_prior_scale=4.0: adds a supervised token/category prior to category logits.")
        print(
            f"  early_stopping_patience={EARLY_STOPPING_PATIENCE}: gives the lower "
            "learning rate more epochs before stopping."
        )
        print(
            "  checkpoint_metric=intent_match: "
            f"{INTENT_CATEGORY_WEIGHT:.1f}*category_accuracy + "
            f"{INTENT_CONSTRAINT_WEIGHT:.1f}*constraint_accuracy + "
            f"{INTENT_NEGATION_WEIGHT:.1f}*negation_recall*(1-false_positive_rate) + "
            f"{INTENT_QUALITY_WEIGHT:.1f}*quality_f1."
        )
        print(
            f"  loss_weights: category={CATEGORY_LOSS_WEIGHT}, price={PRICE_LOSS_WEIGHT}, "
            f"quality={QUALITY_LOSS_WEIGHT}, negation={NEGATION_LOSS_WEIGHT}."
        )
        print(
            "  Category has the highest weight because it is the main routing "
            "decision; the other heads refine the result after category selection."
        )

    def _print_final_report(
        self,
        final_train_loss,
        final_validation_loss,
        final_stats,
        best_category_stats,
    ):
        initial_categories = self.initial_validation_stats["per_category_accuracy"]
        improvements = []
        for category in self.categories:
            improvements.append(
                (
                    best_category_stats[category] - initial_categories[category],
                    category,
                    initial_categories[category],
                    best_category_stats[category],
                )
            )
        improvements.sort(reverse=True)
        weak = sorted(
            [(accuracy, category) for category, accuracy in best_category_stats.items()]
        )

        print()
        print("Final training report")
        print(f"  Best epoch: {self.best_epoch}")
        print(f"  Final train loss: {final_train_loss:.4f}")
        print(f"  Final validation loss: {final_validation_loss:.4f}")
        if self.best_validation_loss is None:
            print("  Best checkpoint: no intent checkpoint was saved")
        else:
            print(f"  Best checkpoint validation loss: {self.best_validation_loss:.4f}")
            print(f"  Best checkpoint intent match: {self.best_intent_match:.4f}")
        print(f"  Final validation intent match: {final_stats['intent_match']:.4f}")
        print(
            "  Category accuracy before vs after training: "
            f"{self.initial_validation_stats['category_accuracy']:.3f} -> "
            f"{final_stats['category_accuracy']:.3f}"
        )
        print("  Categories improved most:")
        for change, category, before, after in improvements[:3]:
            print(f"    {category}: {before:.2f} -> {after:.2f} ({change:+.2f})")
        print("  Categories still weak:")
        for accuracy, category in weak[:3]:
            print(f"    {category}: {accuracy:.2f}")
        print(f"  Best weights saved to {self.best_weights_path}")
        print(
            "  Latest checkpoints saved to "
            f"{self.checkpoint_latest_path}, {self.checkpoint_prev1_path}, "
            f"{self.checkpoint_prev2_path}"
        )


def print_gradient_derivations():
    print("Gradient derivations are documented in model/trainer.py.")
    print("Key shortcuts used:")
    print("  softmax + cross entropy: dL/dz = probability - one_hot_target")
    print("  MSE price head: dL/dr = 2 * (prediction - target)")
    print("  sigmoid + BCE: dL/dz = probability - binary_target")
    print("  linear layer: dL/dW[i][j] = input[i] * dL/dz[j]")
    print("  L2 regularization: d/dw of (lambda / 2) * w^2 = lambda * w")
    print("  Gaussian prior: log p(w) contributes -sum(w^2) / (2 * sigma^2), matching L2")
    print("  attention: backpropagates through C=A V, softmax scores, QK^T, and Q/K/V projections")
    print()


def print_head_retraining_explanation():
    print("Head-specific retraining")
    print(
        "  This run loads data/best_weights.json and updates only W_quality, "
        "b_quality, W_negation, and b_negation."
    )
    print(
        "  The optimizer receives a trainable-name filter, so even when full "
        "gradient tensors exist, apply_gradients ignores every frozen parameter."
    )
    print(
        "  Label smoothing replaces hard 0/1 targets with 0.1/0.9 targets. "
        "That keeps the loss from rewarding probabilities driven all the way "
        "to 0 or 1, so a head that starts learning the wrong direction is not "
        "pushed into an overconfident corner that later examples must undo."
    )
    print(
        "  Negation positives are weighted 4x because exclusions are rare; "
        "missing a true exclusion contributes more loss than a common negative "
        "label."
    )
    print()


if __name__ == "__main__":
    Trainer(
        learning_rate=HEAD_RETRAIN_LEARNING_RATE,
        epochs=HEAD_RETRAIN_EPOCHS,
    ).retrain_heads()
