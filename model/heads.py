"""Prediction helpers for output heads."""

import re


from model.output_heads import (
    DEFAULT_QUALITY_LABELS,
    NegationSpanHead as OutputNegationSpanHead,
    QUALITY_SIGNAL_LEXICON,
    QUALITY_SIMILARITY_THRESHOLD,
    QualityPresenceHead,
)


DEFAULT_THRESHOLD = 0.5
NEGATION_MARKERS = [
    "not",
    "no",
    "without",
    "dont",
    "doesn't",
    "avoid",
    "never",
    "except",
    "excluding",
    "instead of",
    "rather than",
    "non",
    "free of",
    "minus",
    "hate",
    "skip",
    "nothing with",
    "none of",
]


def labels_above_threshold(probabilities, labels, threshold=DEFAULT_THRESHOLD):
    """Return labels whose sigmoid probabilities exceed the chosen threshold."""
    output = []
    for index, probability in enumerate(probabilities):
        if probability > threshold:
            output.append(labels[index])
    return output


class ThresholdedSigmoidHead:
    """Small wrapper for converting sigmoid probabilities into multi-label output."""

    def __init__(self, labels, threshold=DEFAULT_THRESHOLD):
        self.labels = list(labels)
        self.threshold = threshold

    def predict(self, probabilities, threshold=None):
        active_threshold = self.threshold if threshold is None else threshold
        return labels_above_threshold(probabilities, self.labels, active_threshold)


class NegationSpanHead:
    """Two-stage deterministic negation decoder.

    Stage 1 scans tokens for explicit negation markers. If there are none, the
    head returns an empty list and never attempts label mapping. Stage 2 inspects
    only the short span after each marker and maps observed span tokens back to
    labels in the negation vocabulary.
    """

    SPAN_TOKEN_LIMIT = 3
    CHARACTER_OVERLAP_THRESHOLD = 0.60

    def __init__(
        self,
        negation_vocab,
        tokenizer=None,
        token_to_id=None,
        id_to_token=None,
    ):
        self.negation_vocab = list(negation_vocab)
        self.id_to_token = self._build_id_to_token(tokenizer, token_to_id, id_to_token)
        self.marker_token_sequences = self._build_marker_token_sequences()
        self.label_token_sequences = [
            (label, self._split_phrase(label)) for label in self.negation_vocab
        ]

    def predict(self, tokens):
        markers = self.detect_markers(tokens)
        if not markers:
            return []

        spans = self.extract_spans(tokens, markers)
        return self.map_to_labels(spans)

    def detect_markers(self, tokens):
        tokens = self._tokens_from_query(tokens)
        normalized_tokens = [self._normalize_token(token) for token in tokens]
        markers = []
        used_positions = set()

        for index in range(len(tokens)):
            if index in used_positions:
                continue

            for marker, marker_tokens in self.marker_token_sequences:
                marker_length = len(marker_tokens)
                candidate = normalized_tokens[index : index + marker_length]
                if candidate == marker_tokens:
                    markers.append((marker, index))
                    for used_index in range(index, index + marker_length):
                        used_positions.add(used_index)
                    break

        return markers

    def extract_spans(self, tokens, marker_positions):
        tokens = self._tokens_from_query(tokens)
        normalized_tokens = [self._normalize_token(token) for token in tokens]
        spans = []

        for marker, position in marker_positions:
            marker_length = self._marker_length_at(marker, normalized_tokens, position)
            start = position + marker_length
            span = []
            for token in tokens[start : start + self.SPAN_TOKEN_LIMIT]:
                if self._is_span_boundary(token):
                    break
                span.append(token)
            if span:
                spans.append(span)

        return spans

    def map_to_labels(self, spans):
        output = []
        seen = set()

        for span in spans:
            covered_positions = set()

            for label, start, end in self._exact_phrase_matches(span):
                self._append_label(label, output, seen)
                for position in range(start, end):
                    covered_positions.add(position)

            for index, token in enumerate(span):
                if index in covered_positions:
                    continue

                label = self._exact_token_label(token)
                if label is None:
                    label = self._closest_overlap_label(token)
                self._append_label(label, output, seen)

        return output

    def _build_id_to_token(self, tokenizer, token_to_id, id_to_token):
        if id_to_token is not None:
            return dict(id_to_token)
        if tokenizer is not None and hasattr(tokenizer, "id_to_token"):
            return dict(tokenizer.id_to_token)
        if token_to_id is not None:
            return {token_id: token for token, token_id in token_to_id.items()}
        if tokenizer is not None and hasattr(tokenizer, "token_to_id"):
            return {
                token_id: token
                for token, token_id in tokenizer.token_to_id.items()
            }
        return {}

    def _build_marker_token_sequences(self):
        marker_tokens = []
        expanded_markers = [(marker, marker) for marker in NEGATION_MARKERS]
        expanded_markers.extend(
            [
                ("dont", "don't"),
                ("dont", "do n't"),
                ("doesn't", "doesnt"),
                ("doesn't", "does n't"),
            ]
        )

        seen = set()
        for marker, phrase in expanded_markers:
            tokens = self._split_phrase(phrase)
            if not tokens:
                continue
            key = (marker, tuple(tokens))
            if key in seen:
                continue
            marker_tokens.append((marker, tokens))
            seen.add(key)

        marker_tokens.sort(key=lambda item: len(item[1]), reverse=True)
        return marker_tokens

    def _tokens_from_query(self, query):
        if isinstance(query, str):
            return self._scan_text(query)

        tokens = []
        for item in query:
            if isinstance(item, str):
                tokens.append(item)
            else:
                tokens.append(self.id_to_token.get(item, "<UNK>"))
        return tokens

    def _split_phrase(self, phrase):
        phrase = str(phrase).lower().replace("n't", " nt")
        return [
            self._normalize_token(token)
            for token in self._scan_text(phrase)
            if self._normalize_token(token)
        ]

    def _scan_text(self, text):
        return re.findall(
            r"\$\d+(?:\.\d+)?|\${1,}|\d+(?:\.\d+)?%|[a-z0-9]+(?:-[a-z0-9]+)+|[a-z]+(?:'[a-z]+)+|[a-z]+|\d+(?:\.\d+)?",
            text.lower(),
        )

    def _marker_length_at(self, marker, normalized_tokens, position):
        for candidate_marker, marker_tokens in self.marker_token_sequences:
            if candidate_marker != marker:
                continue
            marker_length = len(marker_tokens)
            if normalized_tokens[position : position + marker_length] == marker_tokens:
                return marker_length
        return 1

    def _exact_phrase_matches(self, span):
        normalized_span = [self._normalize_token(token) for token in span]
        matches = []

        for label, label_tokens in self.label_token_sequences:
            if len(label_tokens) <= 1:
                continue

            for index in range(0, len(normalized_span) - len(label_tokens) + 1):
                end = index + len(label_tokens)
                if normalized_span[index:end] == label_tokens:
                    matches.append((label, index, end))
                    break

        matches.sort(key=lambda item: item[2] - item[1], reverse=True)
        return matches

    def _exact_token_label(self, token):
        normalized_token = self._normalize_token(token)
        for label, label_tokens in self.label_token_sequences:
            if len(label_tokens) == 1 and normalized_token == label_tokens[0]:
                return label
        return None

    def _closest_overlap_label(self, token):
        token_key = self._character_key(token)
        if not token_key:
            return None

        best_label = None
        best_score = self.CHARACTER_OVERLAP_THRESHOLD

        for label, _ in self.label_token_sequences:
            label_key = self._character_key(label)
            score = self._character_overlap(token_key, label_key)
            if score > best_score:
                best_label = label
                best_score = score

        return best_label

    def _is_span_boundary(self, token):
        normalized_token = self._normalize_token(token)
        if self._looks_like_number_or_price(normalized_token):
            return True
        if normalized_token in self._all_marker_tokens():
            return True
        return normalized_token in {
            "than",
            "under",
            "below",
            "over",
            "above",
            "around",
            "about",
            "between",
            "max",
            "maximum",
            "min",
            "minimum",
            "with",
            "for",
        }

    def _looks_like_number_or_price(self, token):
        if token.startswith("$"):
            return True
        if not token:
            return False

        has_digit = False
        for character in token:
            if character.isdigit():
                has_digit = True
                continue
            if character == ".":
                continue
            return False

        return has_digit

    def _all_marker_tokens(self):
        tokens = set()
        for _, marker_tokens in self.marker_token_sequences:
            for token in marker_tokens:
                tokens.add(token)
        return tokens

    def _append_label(self, label, output, seen):
        if label is None:
            return
        if label in seen:
            return
        output.append(label)
        seen.add(label)

    def _normalize_token(self, token):
        token = str(token).lower().replace("'", "")
        if token == "n't" or token == "nt":
            return "nt"
        if len(token) > 3 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 3 and token.endswith("es"):
            return token[:-2]
        if len(token) > 3 and token.endswith("s"):
            return token[:-1]
        return token

    def _character_key(self, value):
        characters = []
        for token in self._split_phrase(value):
            for character in token:
                if character.isalnum():
                    characters.append(character)
        return "".join(characters)

    def _character_overlap(self, left, right):
        if not left or not right:
            return 0.0

        right_counts = {}
        for character in right:
            right_counts[character] = right_counts.get(character, 0) + 1

        shared = 0
        for character in left:
            remaining = right_counts.get(character, 0)
            if remaining <= 0:
                continue
            shared = shared + 1
            right_counts[character] = remaining - 1

        return (2.0 * shared) / (len(left) + len(right))


NegationSpanHead = OutputNegationSpanHead
