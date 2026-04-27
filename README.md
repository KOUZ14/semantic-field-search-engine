# semantic-field-search-engine

## Pure Python Search Tokenizer

Run the demo:

```bash
python3 tokenizer.py
```

The implementation is in `tokenizer.py` and uses only the Python standard
library.

## Pure Python Random Embeddings

Run the embedding demo:

```bash
python3 embeddings.py
```

Run all tests:

```bash
python3 -m unittest
```

The implementation is in `embeddings.py` and uses only the Python standard
library. It imports the tokenizer, pastes the tokenizer vocabulary into the
embedding file, assigns every token ID a random list of 64 floating-point
numbers, and implements dot product, vector length, cosine similarity, and query
averaging with plain loops.

An embedding is a vector: a fixed-size list of numbers that stands in for a
token. In this project, each token has 64 numbers. At initialization those
numbers do not mean anything semantic yet. They are random starting values. That
is why the demo prints unrelated-looking cosine similarity scores for different
word pairs.

Training later will adjust those numbers so tokens used in similar contexts move
closer together and tokens used in different contexts move farther apart. Cosine
similarity measures that closeness by comparing vector direction rather than raw
size.

A full query can contain many token IDs, but search usually needs one vector for
the whole query. The starter approach is to look up every token embedding, add
the vectors dimension by dimension, and divide each dimension by the number of
tokens. That average keeps the final query vector at 64 numbers while giving
every query token a vote.

## Decisions

- Lowercasing happens before token scanning so `Best`, `BEST`, and `best` share
  one vocabulary entry.
- Prices such as `$80` and `$19.99` stay as single tokens because the dollar sign
  changes the meaning of the number.
- Percentages such as `20%` and `12.5%` stay as single tokens for the same
  reason.
- Hyphenated words are kept twice: first as the full compound token, then as
  subword pieces. For example, `water-resistant` becomes
  `water-resistant`, `water`, `resistant`. This preserves the specific phrase
  while still allowing matches on the component words.
- Contractions are split into meaningful pieces. For example, `isn't` becomes
  `is`, `n't`, and `won't` becomes `will`, `n't`.
- Punctuation is ignored unless it is part of a known token shape such as `$80`,
  `20%`, `isn't`, or `trail-running`.
- Vocabulary IDs are assigned in first-seen order from the training sentences,
  which makes the output deterministic and easy to inspect.
- ID `0` is reserved for `<UNK>`, so words missing from the training vocabulary
  still encode cleanly instead of raising an error.
- Decoding converts IDs back to tokens. Unknown IDs also decode to `<UNK>`.

## Pure Python Attention

Run the attention demo:

```bash
python3 attention.py
```

The implementation is in `attention.py` and uses only Python's standard
library. It implements scaled dot-product attention with explicit loops:

1. Start with one vector per token.
2. For the current token, treat its vector as the query.
3. Treat every token vector as a key.
4. Compare the query to each key with a dot product.
5. Divide each dot product by `sqrt(vector_dimension)`.
6. Run softmax over those scores so they become weights that add up to `1`.
7. Build the new token vector with a weighted sum of all value vectors.

For the teaching demo, the same input vectors are used as queries, keys, and
values. Production transformers usually learn separate query, key, and value
projection matrices, but the core arithmetic is the same.

The demo query is:

```text
best running shoe for under $80
```

Its vectors use five readable dimensions:

```text
[quality, activity, product, shopping-intent, price-limit]
```

Those hand-built vectors make the attention table interpretable. `running` and
`shoe` share activity/product dimensions, so their dot product is high.
`under` and `$80` share price-limit dimensions, so that link is high too.

Plain English: attention lets each token ask, "which other tokens have numbers
that match mine?" Matching tokens receive larger softmax weights. The output for
each token is then a weighted blend of all token vectors, so each token now
carries some context from the rest of the query.

## Pure Python Encoder Block

Run the encoder demo:

```bash
python3 encoder.py
```

The implementation is in `encoder.py` and uses only Python's standard library.
It tokenizes the query, looks up the existing embedding vectors, runs
full-sequence attention, applies a two-layer feedforward block with hand-written
matrix multiplication and ReLU, then mean-pools the final token vectors into one
64-number query vector.

## Demo Training Sentences

```text
Best running shoe for under $80.
Something warm to wear hiking, not too bulky.
Cheap laptop that actually lasts!
Water-resistant jacket at 20% off isn't too bulky.
Women's trail-running shoes won't slip.
```

## Required Demo Queries

```text
best running shoe for under $80
something warm to wear hiking not too bulky
cheap laptop that actually lasts
```
