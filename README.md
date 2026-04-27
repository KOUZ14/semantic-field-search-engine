# Semantic Field Search Engine

A pure-Python search engine experiment that tries to understand what a shopper
means, not just which words they typed.

For example, a normal keyword search might treat this query as a bag of words:

```text
waterproof hiking boot without leather under $120
```

This project tries to read the intent behind it:

- the shopper wants footwear or outdoor gear
- the product is probably a hiking boot
- the price should be at most `$120`
- `waterproof` is a wanted feature
- `leather` is something to avoid

The engine then uses that structured understanding to rank product records.

## Why This Exists

Most simple search systems match exact words. That works for easy searches like
`laptop`, but it breaks down when people search the way they actually think:

- `something warm to wear hiking not too bulky`
- `cheap laptop that actually lasts`
- `gift for someone who has everything`
- `running shoes no leather`

Those searches include vague needs, price limits, quality signals, and things
the shopper does not want. This repo is a from-scratch learning project that
builds a small search pipeline to handle those signals without external machine
learning libraries.

Everything is written with the Python standard library. There is no NumPy,
PyTorch, TensorFlow, pandas, or scikit-learn.

## What It Does

The project has four main jobs:

1. Read a search query and split it into meaningful pieces.
2. Predict useful shopping intent, such as category, price, qualities, and
   exclusions.
3. Store product data collected by a small crawler.
4. Rank products through a semantic field pipeline that turns query intent into
   product scores.

In plain English, the system tries to answer:

> "What kind of thing is this person looking for, what constraints matter, and
> which products best match that?"

## Quick Start

Run the full test suite:

```bash
python3 -m unittest
```

Run the main search pipeline with built-in test searches:

```bash
python3 engine/main.py
```

Run the interactive search prompt:

```bash
python3 engine/main.py --interactive
```

Inside interactive mode, type a query such as:

```text
best running shoe for under $80
```

You can also type:

```text
stats
refresh footwear
quit
```

`stats` shows stored product counts. `refresh footwear` runs the crawler for a
category. `quit` exits the prompt.

## Example Search Flow

When a query comes in, the engine moves through this pipeline:

```text
raw query
  -> tokenizer
  -> query model
  -> semantic field injection
  -> field solver
  -> product readout
  -> ranked results
```

For a query like:

```text
cheap laptop good battery not subscription
```

the model looks for:

- category: electronics
- product type: laptop
- quality signals: cheap, good battery
- negations: subscription

The field engine then uses those signals to score available products.

## Project Structure

```text
tokenizer.py              Splits raw searches into tokens.
embeddings.py             Creates small numeric vectors for tokens.
attention.py              Implements attention with plain Python loops.
encoder.py                Turns a token sequence into one query vector.
output_heads.py           Early demo heads for category, price, quality, negation.

data_builder.py           Generates balanced training and validation queries.
model/trainer.py          Trains the query model and saves checkpoints.
model/output_heads.py     Lexicon-backed quality and negation heads.
model/threshold_optimizer.py
                          Calibrates label thresholds.

crawler/                  Fetches, parses, and stores product pages.
engine/                   Runs the semantic field search pipeline.
tests/evaluate_trained.py Evaluates saved trained weights.

data/                     Training data, vocabulary, weights, product records.
results/                  Evaluation reports and search logs.
```

## The Core Ideas, Without Heavy Math

### Tokenization

The tokenizer turns a sentence into pieces the model can work with. It keeps
important shopping patterns intact:

- `$80` stays together as a price.
- `20%` stays together as a discount.
- `water-resistant` is kept as a full phrase and also split into `water` and
  `resistant`.
- `won't` becomes `will` and `n't`, so negation can still be noticed.

### Embeddings

An embedding is a list of numbers that represents a word or token. Similar
tokens should eventually land near each other in this number space.

This project uses 64-number vectors and shows the mechanics directly with
normal Python lists.

### Attention

Attention lets each token look at the other tokens in the query and decide which
ones matter most. In:

```text
running shoe under $80
```

`running` and `shoe` should influence each other. `under` and `$80` should also
influence each other. Attention is the step that lets those relationships appear
before the query is compressed into one vector.

### Output Heads

After the query becomes a vector, small prediction heads extract useful shopping
fields:

- product category
- price constraints
- quality signals
- negated or excluded terms

The trained model also uses lexical helpers because exact phrases like prices
and exclusions are too important to leave entirely to random numeric features.

### Semantic Field Search

The `engine/` folder turns query intent into a field over a small semantic
space. Product concepts become wells in that space. The query is injected into
the field, the solver lets it settle, and the readout ranks products by how well
they align with the settled field.

That is the reason for the project name: it treats search as a field of meaning
instead of only a list of keyword matches.

## Data and Model Artifacts

This repository includes generated data and saved model artifacts so the engine
can run immediately:

- `data/training_queries.json`
- `data/validation_queries.json`
- `data/vocabulary.json`
- `data/best_weights.json`
- `data/label_thresholds.json`
- `data/products/products.json`

The training set is intentionally balanced across categories such as footwear,
clothing, electronics, accessories, outdoor gear, food, home, sports, beauty,
and other.

## Evaluation

Run the basic evaluator:

```bash
python3 evaluation.py
```

Run the trained-weight evaluator:

```bash
python3 tests/evaluate_trained.py
```

The current trained evaluation report is stored at:

```text
results/evaluation_after_head_rewrite.txt
```

At the time of the saved report, the rewritten heads improved the benchmark
intent score from `65.2%` to `89.2%` and validation intent score from `73.2%` to
`92.4%`.

## Development Commands

Generate the query datasets:

```bash
python3 data_builder.py
```

Retrain the quality and negation heads:

```bash
python3 model/trainer.py
```

Run a tokenizer demo:

```bash
python3 tokenizer.py
```

Run the attention demo:

```bash
python3 attention.py
```

Run all tests:

```bash
python3 -m unittest
```

## Current Limitations

This is a learning-oriented implementation, not a production search service.
Important limitations:

- It uses local JSON files instead of a database.
- The crawler is intentionally simple and depends on page structure.
- The model is small and trained by hand-written gradient code.
- Some ranking behavior is helped by lexical rules.
- There is no web API or frontend yet.

Those constraints are deliberate. The goal is to make the search pipeline easy
to inspect from end to end.

## What Makes This Project Interesting

- It explains the pieces of a neural search pipeline by implementing them
  directly.
- It handles real shopping-query details: prices, vague intent, qualities, and
  negations.
- It includes data generation, training, evaluation, crawling, storage, ranking,
  and logs in one repo.
- It keeps the implementation dependency-free so the mechanics are visible.

If you are new to the project, start with `engine/main.py` for the full system
and `tokenizer.py` for the simplest building block.
