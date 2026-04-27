"""Small search-query tokenizer.

1. Lowercase the raw query.
2. Keep prices and percentages as their own tokens.
3. Keep hyphenated words as a full token and also add their word parts.
4. Split common English contractions into word/subword pieces.
5. Treat punctuation as a separator unless it belongs to a special case.
6. Build a stable first-seen vocabulary and use subword fallback before <UNK>.
"""

import re


class SearchTokenizer:
    """Tokenize search text and convert between tokens and integer IDs."""

    UNKNOWN_TOKEN = "<UNK>"

    def __init__(self):
        self.token_to_id = {self.UNKNOWN_TOKEN: 0}
        self.id_to_token = {0: self.UNKNOWN_TOKEN}

        self._scanner = re.compile(
            r"""
            \$\d+(?:\.\d+)?          # prices, e.g. $80 or $19.99
            |\${1,}                  # loose price shorthand, e.g. $ or $$
            |\d+(?:\.\d+)?%          # percentages, e.g. 20% or 12.5%
            |[a-z]+(?:'[a-z]+)+       # contractions, e.g. don't, they're
            |[a-z0-9]+(?:-[a-z0-9]+)+ # hyphenated words, e.g. water-resistant
            |[a-z]+                   # normal words
            |\d+(?:\.\d+)?           # plain numbers
            """,
            re.VERBOSE,
        )

        self._special_contractions = {
            "can't": ["can", "n't"],
            "won't": ["will", "n't"],
            "shan't": ["shall", "n't"],
        }
        self._contraction_suffixes = (
            "'re",
            "'ve",
            "'ll",
            "'d",
            "'m",
            "n't",
            "'s",
        )

    def tokenize(self, text):
        """Return a list of tokens from a raw search query string."""
        tokens = []
        for match in self._scanner.finditer(text.lower()):
            piece = match.group(0)

            if "-" in piece:
                # Keep the exact compound for phrase meaning, then add subwords so a query can still match individual components.
                tokens.append(piece)
                tokens.extend(part for part in piece.split("-") if part)
                continue

            if "'" in piece:
                tokens.extend(self._split_contraction(piece))
                continue

            tokens.append(piece)

        return tokens

    def build_vocabulary(self, sentences):
        """Assign an integer ID to each unique token in first-seen order."""
        for sentence in sentences:
            for token in self.tokenize(sentence):
                if token not in self.token_to_id:
                    next_id = len(self.token_to_id)
                    self.token_to_id[token] = next_id
                    self.id_to_token[next_id] = token

    def encode(self, text):
        """Convert a raw query string into token IDs."""
        return [self._token_id_for(token) for token in self.tokenize(text)]

    def decode(self, ids):
        """Convert token IDs back into token strings."""
        return [self.id_to_token.get(token_id, self.UNKNOWN_TOKEN) for token_id in ids]

    def vocabulary(self):
        """Return the vocabulary as an ID-sorted list of (token, id) pairs."""
        return sorted(self.token_to_id.items(), key=lambda item: item[1])

    def _token_id_for(self, token):
        if token in self.token_to_id:
            return self.token_to_id[token]

        for subword in self._subword_candidates(token):
            if subword in self.token_to_id:
                return self.token_to_id[subword]

        return self.token_to_id[self.UNKNOWN_TOKEN]

    def _subword_candidates(self, token):
        candidates = []

        if len(token) > 4:
            candidates.append(token[:4])
            candidates.append(token[-4:])
        elif len(token) == 4:
            candidates.append(token[:3])

        return candidates

    def _split_contraction(self, token):
        if token in self._special_contractions:
            return list(self._special_contractions[token])

        for suffix in self._contraction_suffixes:
            if token.endswith(suffix) and len(token) > len(suffix):
                stem = token[: -len(suffix)]
                if suffix == "n't":
                    return [stem, suffix]
                return [stem, suffix]

        # Fallback for uncommon forms with more than one '.
        return [part for part in token.split("'") if part]


def run_demo():
    training_sentences = [
        "Best running shoe for under $80.",
        "Something warm to wear hiking, not too bulky.",
        "Cheap laptop that actually lasts!",
        "Water-resistant jacket at 20% off isn't too bulky.",
        "Women's trail-running shoes won't slip.",
    ]

    queries = [
        "best running shoe for under $80",
        "something warm to wear hiking not too bulky",
        "cheap laptop that actually lasts",
    ]

    tokenizer = SearchTokenizer()
    tokenizer.build_vocabulary(training_sentences)

    print("Vocabulary:")
    for token, token_id in tokenizer.vocabulary():
        print(f"{token_id:2d}: {token}")

    print("\nQuery outputs:")
    for query in queries:
        ids = tokenizer.encode(query)
        tokens = tokenizer.decode(ids)
        print(f"{query!r}")
        print(f"  tokens: {tokenizer.tokenize(query)}")
        print(f"  ids:    {ids}")
        print(f"  back:   {tokens}")

    unknown_query = "premium breathable socks"
    print("\nUnknown-token example:")
    print(f"{unknown_query!r}")
    print(f"  tokens: {tokenizer.tokenize(unknown_query)}")
    print(f"  ids:    {tokenizer.encode(unknown_query)}")


if __name__ == "__main__":
    run_demo()
