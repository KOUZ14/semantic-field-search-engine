"""Lexicon-anchored output heads."""

import re


QUALITY_SIMILARITY_THRESHOLD = 0.82


QUALITY_SIGNAL_LEXICON = {
    "best": ["best", "top", "highest rated", "number one", "#1"],
    "good": ["good quality", "solid", "well reviewed", "decent", "quality"],
    "durable": [
        "durable",
        "lasts",
        "sturdy",
        "tough",
        "strong",
        "long lasting",
        "well built",
    ],
    "cheap": [
        "cheap",
        "budget",
        "affordable",
        "inexpensive",
        "low cost",
        "value",
        "$$",
        "bucks",
        "not too expensive",
        "less expensive",
    ],
    "comfy": ["comfy", "super comfy", "extra comfy", "cozy feel"],
    "cheap but good": [
        "cheap but good",
        "cheap and good",
        "budget but good",
        "affordable but good",
        "good value",
    ],
    "warm": ["warm", "insulated", "thermal", "cold weather", "winter ready"],
    "dressy": ["dressy", "formal", "smart", "polished", "wedding appropriate"],
    "grippy": ["grippy", "grip", "non slip", "traction", "sticky grip"],
    "not ugly": ["not ugly", "not fugly", "doesnt look ugly", "looks okay"],
    "easy on feet": ["easy on feet", "all day comfort", "feet dont hurt"],
    "breathable": ["breathable", "airflow", "ventilated", "not hot", "cooling"],
    "lightweight": ["lightweight", "light", "not heavy", "portable", "easy to carry"],
    "non slip": ["non slip", "non-slip", "no slip", "slip resistant", "anti slip"],
    "arch support": ["arch support", "supportive arch", "supports arches"],
    "black": ["black", "jet black", "matte black", "dark black"],
    "for flat feet": ["for flat feet", "flat feet", "flat foot"],
    "wide toe box": ["wide toe box", "roomy toe box", "wide toe"],
    "waterproof": ["waterproof", "water resistant", "weatherproof", "dry", "rain"],
    "gift": ["gift", "giftable", "present", "good gift"],
    "better": ["better", "upgrade", "improved", "better than"],
    "cozy": ["cozy", "snuggly", "cozy feel", "warm cozy"],
    "cute": ["cute", "adorable", "pretty", "sweet looking"],
    "warm but thin": ["warm but thin", "thin but warm", "warm not bulky"],
    "plain": ["plain", "basic", "no frills", "simple looking"],
    "soft": ["soft", "plush", "gentle feel", "silky"],
    "nice looking": ["nice looking", "good looking", "looks nice", "stylish"],
    "plus size": ["plus size", "plus-size", "extended size"],
    "water resistant": ["water resistant", "water-resistant", "splash resistant"],
    "stretchy": ["stretchy", "stretch", "flexible", "elastic"],
    "office casual": ["office casual", "business casual", "work casual"],
    "petite": ["petite", "short fit", "petite fit"],
    "reliable": ["reliable", "dependable", "doesnt fail", "consistent"],
    "cheap but decent": [
        "cheap but decent",
        "budget but decent",
        "affordable but decent",
    ],
    "portable": ["portable", "easy to carry", "carry around", "travel friendly"],
    "fast": ["fast", "quick", "speed", "performance", "powerful", "snappy"],
    "easy setup": ["easy setup", "easy to setup", "easy to set up", "simple setup"],
    "kid proof": ["kid proof", "kid-proof", "child proof", "drop proof"],
    "quiet": ["quiet", "silent", "noise free", "not loud"],
    "refurbished": ["refurbished", "used", "second hand", "renewed"],
    "noise canceling": [
        "noise canceling",
        "noise cancelling",
        "noise cancellation",
        "anc",
    ],
    "usb c": ["usb c", "usb-c", "type c", "type-c"],
    "small": ["small", "compact", "mini", "little"],
    "backlit": ["backlit", "backlight", "lit keys", "lighted keys"],
    "good camera": ["good camera", "great camera", "nice camera", "sharp camera"],
    "long battery": ["battery", "long battery", "all day", "lasts all day"],
    "fast charging": ["fast charging", "quick charging", "charges fast"],
    "classy": ["classy", "elegant", "refined", "tasteful"],
    "low key": ["low key", "low-key", "subtle", "understated"],
    "sturdy": ["sturdy", "solid build", "well built", "strong"],
    "travel friendly": [
        "travel friendly",
        "travel-friendly",
        "easy to pack",
        "packs well",
    ],
    "simple": ["simple", "basic", "minimal", "uncomplicated"],
    "slim": ["slim", "thin", "low profile", "sleek"],
    "anti theft": ["anti theft", "secure", "lockable", "rfid"],
    "minimal": ["minimal", "minimalist", "clean design", "simple design"],
    "rugged": ["rugged", "tough", "heavy duty", "hard wearing"],
    "light": ["light", "not heavy", "lightweight", "low weight"],
    "packable": ["packable", "packs down", "easy to pack", "stuffable"],
    "beginner friendly": [
        "beginner friendly",
        "beginner-friendly",
        "good for beginners",
        "easy for beginners",
    ],
    "rain proof": ["rain proof", "rainproof", "rain-proof", "rain resistant"],
    "compact": ["compact", "small", "mini", "travel size", "fits in pocket"],
    "bear safe": ["bear safe", "bear-safe", "bear proof", "bear resistant"],
    "two person": ["two person", "two-person", "2 person", "2-person"],
    "rechargeable": ["rechargeable", "usb", "wireless charging"],
    "healthy-ish": ["healthy-ish", "healthyish", "somewhat healthy", "healthy"],
    "spicy": ["spicy", "hot", "has heat", "peppery"],
    "fancy": ["fancy", "premium", "upscale", "luxury"],
    "quick": ["quick", "fast", "ready fast", "speedy"],
    "not too sweet": ["not too sweet", "less sweet", "low sweetness"],
    "kid friendly": ["kid friendly", "kid-friendly", "child friendly"],
    "vegan": ["vegan", "plant based", "plant-based", "animal free"],
    "high protein": ["high protein", "protein packed", "lots of protein"],
    "decaf": ["decaf", "decaffeinated", "no caffeine", "caffeine free"],
    "single origin": ["single origin", "single-origin", "single source"],
    "family size": ["family size", "family-size", "bulk size"],
    "organic": ["organic", "certified organic", "organically grown"],
    "low sugar": ["low sugar", "less sugar", "reduced sugar"],
    "space saving": ["space saving", "space-saving", "saves space"],
    "machine washable": ["machine washable", "washable", "easy to wash"],
    "non toxic": ["non toxic", "safe", "bpa free", "chemical free", "natural"],
    "ergonomic": ["ergonomic", "ergonomical", "back support", "wrist support"],
    "blackout": ["blackout", "room darkening", "blocks light"],
    "easy clean": ["easy clean", "easy to clean", "wipe clean"],
    "modern": ["modern", "contemporary", "current style", "updated"],
    "small space": ["small space", "for small spaces", "tiny apartment"],
    "safe": ["safe", "safety", "protective", "secure"],
    "not bulky": ["not bulky", "not too bulky", "slim", "low bulk"],
    "adjustable": ["adjustable", "adjusts", "custom fit", "customizable"],
    "competition size": ["competition size", "regulation size", "official size"],
    "foldable": ["foldable", "collapsible", "packable", "folds"],
    "padded": ["padded", "cushioned", "extra padding", "soft padding"],
    "youth": ["youth", "kids size", "child size", "junior"],
    "beginner": ["beginner", "starter", "entry level", "novice"],
    "gentle": ["gentle", "mild", "soft", "sensitive"],
    "clean": ["clean", "clean beauty", "clean ingredients", "pure"],
    "not greasy": ["not greasy", "non greasy", "non-greasy", "oil free"],
    "long lasting": [
        "long lasting",
        "long-lasting",
        "lasts",
        "lasts long",
        "last long",
    ],
    "curly hair": ["curly hair", "for curls", "curl friendly", "curly"],
    "matte": ["matte", "not shiny", "shine free", "flat finish"],
    "hydrating": ["hydrating", "moisturizing", "moisture"],
    "travel size": ["travel size", "travel-size", "tsa size", "mini size"],
    "cruelty free": ["cruelty free", "cruelty-free", "not tested on animals"],
    "sensitive skin": ["sensitive skin", "for sensitive skin", "sensitivity"],
    "spf 50": ["spf 50", "spf50", "50 spf", "sun protection"],
    "spf": ["spf", "sunscreen", "sun protection", "uv"],
    "useful": ["useful", "practical", "actually useful", "helpful"],
    "fun": ["fun", "colorful", "playful", "bright"],
    "practical": ["practical", "useful", "functional", "sensible"],
    "weird but good": ["weird but good", "odd but good", "quirky but good"],
    "magnetic": ["magnetic", "magnetized", "with magnet", "magnets"],
    "creative": ["creative", "crafty", "artistic", "imaginative"],
    "reusable": ["reusable", "reuseable", "use again", "reusable again"],
    "kid safe": ["kid safe", "kid-safe", "child safe", "safe for kids"],
    "uv protection": ["uv protection", "uv blocking", "uv resistant", "uv"],
    "comfortable": ["comfortable", "comfy", "cozy", "soft", "cushioned", "ergonomic"],
    "long_lasting": [
        "long_lasting",
        "long lasting",
        "long-lasting",
        "lasts",
        "lasts long",
    ],
    "good tasting": ["good tasting", "tastes good", "good flavor", "flavorful"],
    "low scent": ["low scent", "low fragrance", "unscented", "mild scent"],
    "easy": ["easy", "simple", "easy to use", "straightforward"],
}


DEFAULT_QUALITY_LABELS = list(QUALITY_SIGNAL_LEXICON)

NEGATION_MARKERS = [
    "not",
    "no",
    "without",
    "dont",
    "do not",
    "don't",
    "doesnt",
    "doesn't",
    "avoid",
    "never",
    "except",
    "excluding",
    "instead of",
    "rather than",
    "free of",
    "minus",
    "hate",
    "hates",
    "skip",
    "nothing with",
    "none of",
    "wont",
    "won't",
]


class QualityPresenceHead:
    """Quality detector anchored to explicit query evidence."""

    FALLBACK_STOPWORDS = {
        "a",
        "an",
        "and",
        "but",
        "for",
        "in",
        "of",
        "or",
        "the",
        "to",
        "with",
    }

    def __init__(
        self,
        labels=None,
        tokenizer=None,
        token_to_id=None,
        id_to_token=None,
        embedding_matrix=None,
        similarity_threshold=QUALITY_SIMILARITY_THRESHOLD,
        lexicon=None,
    ):
        self.labels = list(DEFAULT_QUALITY_LABELS if labels is None else labels)
        self.token_to_id = self._build_token_to_id(tokenizer, token_to_id)
        self.id_to_token = self._build_id_to_token(tokenizer, token_to_id, id_to_token)
        self.embedding_matrix = embedding_matrix
        self.similarity_threshold = similarity_threshold
        self.lexicon = self._build_lexicon(lexicon or QUALITY_SIGNAL_LEXICON)
        self.label_trigger_sequences = self._build_label_trigger_sequences()
        self.trigger_token_index = self._build_trigger_token_index()

    def predict(self, query, token_embeddings=None):
        tokens = self._tokens_from_query(query)
        if not tokens:
            return []

        normalized_tokens = [self._normalize_token(token) for token in tokens]
        matched_positions = set()
        direct_matches = []

        for label_index, label in enumerate(self.labels):
            positions = self._label_evidence_positions(label, normalized_tokens)
            if positions:
                direct_matches.append((positions[0], label_index, label))
                matched_positions.update(positions)

        direct_matches.sort()
        output = []
        seen = set()
        for _position, _label_index, label in direct_matches:
            if label not in seen:
                output.append(label)
                seen.add(label)

        return self._suppress_overlapping_labels(output)

    def _build_lexicon(self, lexicon):
        output = {}
        for label in self.labels:
            triggers = []
            if label in lexicon:
                triggers.extend(lexicon[label])
            triggers.extend(self._derived_triggers(label))

            deduped = []
            seen = set()
            for trigger in triggers:
                normalized = " ".join(self._split_phrase(trigger))
                if normalized and normalized not in seen:
                    deduped.append(trigger)
                    seen.add(normalized)
            output[label] = deduped
        return output

    def _derived_triggers(self, label):
        readable = str(label).replace("_", " ").replace("-", " ")
        compact = readable.replace(" ", "")
        hyphenated = readable.replace(" ", "-")
        return [readable, hyphenated, compact]

    def _build_token_to_id(self, tokenizer, token_to_id):
        if token_to_id is not None:
            return dict(token_to_id)
        if tokenizer is not None and hasattr(tokenizer, "token_to_id"):
            return dict(tokenizer.token_to_id)
        return {}

    def _build_id_to_token(self, tokenizer, token_to_id, id_to_token):
        if id_to_token is not None:
            return dict(id_to_token)
        if tokenizer is not None and hasattr(tokenizer, "id_to_token"):
            return dict(tokenizer.id_to_token)
        if token_to_id is not None:
            return {token_id: token for token, token_id in token_to_id.items()}
        return {}

    def _build_label_trigger_sequences(self):
        label_sequences = {}
        for label, triggers in self.lexicon.items():
            sequences = []
            seen = set()
            for trigger in triggers:
                sequence = [
                    self._normalize_token(token)
                    for token in self._split_phrase(trigger)
                ]
                key = tuple(sequence)
                if sequence and key not in seen:
                    sequences.append(sequence)
                    seen.add(key)
            sequences.sort(key=len, reverse=True)
            label_sequences[label] = sequences
        return label_sequences

    def _build_trigger_token_index(self):
        index = {}
        for label, sequences in self.label_trigger_sequences.items():
            for sequence in sequences:
                for token in sequence:
                    if token in self.FALLBACK_STOPWORDS:
                        continue
                    if token not in index:
                        index[token] = []
                    if label not in index[token]:
                        index[token].append(label)
        return index

    def _tokens_from_query(self, query):
        if isinstance(query, str):
            return self._tokenize_text(query)

        tokens = []
        for item in query:
            if isinstance(item, str):
                tokens.append(item)
            else:
                tokens.append(self.id_to_token.get(item, "<UNK>"))
        return tokens

    def _tokenize_text(self, text):
        pieces = self._scan_text(text)
        tokens = []
        for piece in pieces:
            tokens.append(piece)
            if "-" in piece:
                tokens.extend(part for part in piece.split("-") if part)
        return tokens

    def _split_phrase(self, phrase):
        tokens = self._scan_text(str(phrase).lower())
        expanded = []
        for token in tokens:
            if "-" in token:
                expanded.extend(part for part in token.split("-") if part)
            else:
                expanded.append(token)
        return expanded

    def _scan_text(self, text):
        return re.findall(
            r"#\d+|\$\d+(?:\.\d+)?|\${1,}|\d+(?:\.\d+)?%|"
            r"[a-z0-9]+(?:-[a-z0-9]+)+|[a-z]+(?:'[a-z]+)+|"
            r"[a-z]+|\d+(?:\.\d+)?",
            text.lower(),
        )

    def _label_evidence_positions(self, label, tokens):
        if label == "warm":
            return []

        for sequence in self.label_trigger_sequences.get(label, []):
            positions = self._sequence_positions(tokens, sequence)
            if positions:
                return positions
        return []

    def _sequence_positions(self, tokens, sequence):
        if not sequence or len(sequence) > len(tokens):
            return []

        for index in range(0, len(tokens) - len(sequence) + 1):
            if tokens[index : index + len(sequence)] != sequence:
                continue
            if self._is_negated_quality_use(tokens, index, sequence):
                continue
            return list(range(index, index + len(sequence)))
        return []

    def _is_negated_quality_use(self, tokens, index, sequence):
        negated_label_starts = {"not", "no", "without", "dont", "doesnt", "never"}
        if sequence and sequence[0] in negated_label_starts:
            return False

        previous = tokens[max(0, index - 3) : index]
        if not previous:
            return False

        previous_phrase = " ".join(previous)
        negation_phrases = {
            "not",
            "no",
            "without",
            "avoid",
            "never",
            "dont",
            "doesnt",
            "do not",
            "does not",
            "do nt",
            "do n't",
            "does nt",
            "does n't",
        }
        for phrase in negation_phrases:
            if previous_phrase == phrase or previous_phrase.endswith(" " + phrase):
                return True
        return False

    def _embedding_matches(self, tokens, matched_positions, token_embeddings):
        if self.embedding_matrix is None and token_embeddings is None:
            return []

        output = []
        seen = set()
        normalized_tokens = [self._normalize_token(token) for token in tokens]

        for index, token in enumerate(normalized_tokens):
            if index in matched_positions:
                continue
            if token == "<unk>" or token in self.trigger_token_index:
                continue

            query_vector = self._query_vector(index, token, token_embeddings)
            if query_vector is None:
                continue

            best_similarity = self.similarity_threshold
            best_labels = []
            for trigger_token, labels in self.trigger_token_index.items():
                trigger_vector = self._embedding_for_token(trigger_token)
                if trigger_vector is None:
                    continue
                similarity = self._cosine_similarity(query_vector, trigger_vector)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_labels = labels

            for label in best_labels:
                if label not in seen:
                    output.append(label)
                    seen.add(label)

        return output

    def _query_vector(self, index, token, token_embeddings):
        if token_embeddings is not None and index < len(token_embeddings):
            if self.token_to_id and token not in self.token_to_id:
                return None
            return token_embeddings[index]
        return self._embedding_for_token(token)

    def _embedding_for_token(self, token):
        if self.embedding_matrix is None:
            return None
        token_id = self.token_to_id.get(token)
        if token_id is None:
            return None
        if token_id < 0 or token_id >= len(self.embedding_matrix):
            return None
        return self.embedding_matrix[token_id]

    def _cosine_similarity(self, left, right):
        dot_product = 0.0
        left_norm = 0.0
        right_norm = 0.0

        for left_value, right_value in zip(left, right):
            dot_product = dot_product + left_value * right_value
            left_norm = left_norm + left_value * left_value
            right_norm = right_norm + right_value * right_value

        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return dot_product / ((left_norm ** 0.5) * (right_norm ** 0.5))

    def _normalize_token(self, token):
        token = str(token).lower()
        if token == "n't":
            return "nt"
        if len(token) > 3 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 3 and token.endswith("es"):
            return token[:-2]
        if len(token) > 3 and token.endswith("s"):
            return token[:-1]
        return token

    def _suppress_overlapping_labels(self, labels):
        label_set = set(labels)
        suppressed = set()

        if "lightweight" in label_set:
            suppressed.add("light")
        if "waterproof" in label_set:
            suppressed.update(["water resistant", "rain proof"])
        if "comfortable" in label_set:
            suppressed.add("comfy")
        if "long_lasting" in label_set:
            suppressed.add("long lasting")

        return [label for label in labels if label not in suppressed]


class NegationSpanHead:
    """Deterministic decoder for explicit negated spans.

    The head is intentionally marker gated. It returns literal spans that follow
    explicit exclusion markers, which keeps no-marker queries from inheriting
    unrelated labels from the trained sigmoid head.
    """

    SPAN_TOKEN_LIMIT = 3

    SKIP_AFTER_MARKER = {
        "a",
        "an",
        "the",
        "too",
        "very",
        "really",
        "quite",
        "want",
        "wanting",
        "with",
        "any",
    }

    SPAN_BOUNDARIES = {
        "and",
        "or",
        "but",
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
        "maybe",
        "please",
        "pls",
        "just",
        "instead",
        "rather",
    }

    IGNORED_SINGLE_TOKEN_SPANS = {
        "bad",
        "care",
        "expensive",
        "fancy",
        "heavy",
        "suck",
    }

    IGNORED_MARKER_FOLLOWERS = {
        "dont": {"care"},
        "do not": {"care"},
        "don't": {"care"},
        "doesnt": {"suck"},
        "doesn't": {"suck"},
    }

    def __init__(
        self,
        negation_vocab=None,
        tokenizer=None,
        token_to_id=None,
        id_to_token=None,
    ):
        self.negation_vocab = list(negation_vocab or [])
        self.id_to_token = self._build_id_to_token(tokenizer, token_to_id, id_to_token)
        self.marker_token_sequences = self._build_marker_token_sequences()

    def predict(self, query):
        markers = self.detect_markers(query)
        if not markers:
            return []

        spans = self.extract_spans(query, markers)
        return self.map_to_labels(spans)

    def detect_markers(self, query):
        tokens = self._tokens_from_query(query)
        normalized_tokens = [self._normalize_token(token) for token in tokens]
        markers = []
        used_positions = set()

        for index in range(len(normalized_tokens)):
            if index in used_positions:
                continue

            for marker, marker_tokens in self.marker_token_sequences:
                marker_length = len(marker_tokens)
                if normalized_tokens[index : index + marker_length] != marker_tokens:
                    continue
                markers.append((marker, index))
                for used_index in range(index, index + marker_length):
                    used_positions.add(used_index)
                break

        return markers

    def extract_spans(self, query, marker_positions):
        tokens = self._tokens_from_query(query)
        normalized_tokens = [self._normalize_token(token) for token in tokens]
        spans = []

        for marker, position in marker_positions:
            marker_length = self._marker_length_at(marker, normalized_tokens, position)
            start = position + marker_length
            start = self._skip_after_marker(marker, normalized_tokens, start)
            if start is None:
                continue

            span = []
            for index in range(start, min(len(tokens), start + self.SPAN_TOKEN_LIMIT)):
                normalized = normalized_tokens[index]
                if self._is_span_boundary(normalized):
                    break
                span.append(tokens[index])

            cleaned = self._clean_span(span)
            if cleaned:
                spans.append(cleaned)

        return spans

    def map_to_labels(self, spans):
        output = []
        seen = set()

        for span in spans:
            phrase = self._format_span(span)
            if not phrase or phrase in seen:
                continue
            output.append(phrase)
            seen.add(phrase)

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
        seen = set()
        for marker in NEGATION_MARKERS:
            variants = [marker]
            if marker == "dont":
                variants.extend(["don't", "do n't"])
            if marker == "doesnt":
                variants.extend(["doesn't", "does n't"])
            if marker == "wont":
                variants.extend(["won't", "won t", "wo n't"])

            for variant in variants:
                tokens = self._split_phrase(variant)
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
        return [
            self._normalize_token(token)
            for token in self._scan_text(str(phrase).lower())
            if self._normalize_token(token)
        ]

    def _scan_text(self, text):
        return re.findall(
            r"\$\d+(?:\.\d+)?|\${1,}|\d+(?:\.\d+)?%|"
            r"[a-z0-9]+(?:-[a-z0-9]+)+|[a-z]+(?:'[a-z]+)+|"
            r"[a-z]+|[&]|\d+(?:\.\d+)?",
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

    def _skip_after_marker(self, marker, normalized_tokens, start):
        if start >= len(normalized_tokens):
            return None

        follower = normalized_tokens[start]
        ignored_followers = self.IGNORED_MARKER_FOLLOWERS.get(marker, set())
        if follower in ignored_followers:
            return None

        while start < len(normalized_tokens) and normalized_tokens[start] in self.SKIP_AFTER_MARKER:
            start = start + 1

        if start >= len(normalized_tokens):
            return None
        return start

    def _clean_span(self, span):
        normalized = [self._normalize_token(token) for token in span]

        while normalized and normalized[0] in self.SKIP_AFTER_MARKER:
            normalized.pop(0)
            span = span[1:]

        while normalized and normalized[-1] in {"thing", "stuff", "option"}:
            normalized.pop()
            span = span[:-1]

        if len(normalized) == 1 and normalized[0] in self.IGNORED_SINGLE_TOKEN_SPANS:
            return []

        return span

    def _format_span(self, span):
        normalized = [self._normalize_token(token) for token in span]
        if not normalized:
            return ""

        if normalized == ["h", "m"]:
            return "h&m"
        return " ".join(str(token).lower().replace("'", "") for token in span)

    def _is_span_boundary(self, token):
        if self._looks_like_number_or_price(token):
            return True
        if token in self._all_marker_tokens():
            return True
        return token in self.SPAN_BOUNDARIES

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

    def _normalize_token(self, token):
        token = str(token).lower().replace("'", "")
        if token == "n't" or token == "nt":
            return "nt"
        if token == "wont":
            return "wont"
        if token == "hates":
            return "hate"
        if len(token) > 3 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
        return token


def __getattr__(name):
    raise AttributeError(name)


__all__ = [
    "DEFAULT_QUALITY_LABELS",
    "NegationSpanHead",
    "QUALITY_SIGNAL_LEXICON",
    "QUALITY_SIMILARITY_THRESHOLD",
    "QualityPresenceHead",
]
