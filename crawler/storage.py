"""Persistent product storage for crawler output.

The storage layer intentionally uses plain JSON files:
- ``products.json`` stores full product records.
- ``index.json`` stores compact lookup data keyed by product id.
- ``seen_urls.json`` stores crawl timestamps by URL for deduplication and
  refresh checks.

No database or third-party dependencies are required.
"""

import datetime
import hashlib
import json
import os


class ProductStorage:
    """Store crawled products with file-backed deduplication and querying."""

    def __init__(self, data_dir="data/products"):
        self.data_dir = data_dir
        self.index_path = os.path.join(data_dir, "index.json")
        self.products_path = os.path.join(data_dir, "products.json")
        self.seen_urls_path = os.path.join(data_dir, "seen_urls.json")
        self.vocabulary_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "vocabulary.json",
        )

        os.makedirs(self.data_dir, exist_ok=True)
        self._ensure_json_file(self.index_path, {})
        self._ensure_json_file(self.products_path, [])
        self._ensure_json_file(self.seen_urls_path, {})

    def is_duplicate(self, product):
        """Return True when product matches any duplicate rule."""
        products = self._load_json(self.products_path, [])
        index = self._load_json(self.index_path, {})
        seen_urls = self._load_json(self.seen_urls_path, {})

        url = product.get("url")
        if url and url in seen_urls:
            return True

        name = self._normalize_text(product.get("name"))
        source = self._normalize_text(product.get("source"))
        name_source_key = self._name_source_key(name, source)

        for item in index.values():
            if self._name_source_key(
                self._normalize_text(item.get("name")),
                self._normalize_text(item.get("source")),
            ) == name_source_key:
                return True

        for existing in products:
            if self._normalize_text(existing.get("source")) != source:
                continue
            existing_name = self._normalize_text(existing.get("name"))
            if self._name_similarity(name, existing_name) > 0.90:
                return True

        return False

    def save(self, product):
        """Persist product if new. Return True when saved, False if duplicate."""
        if self.is_duplicate(product):
            return False

        products = self._load_json(self.products_path, [])
        index = self._load_json(self.index_path, {})
        seen_urls = self._load_json(self.seen_urls_path, {})

        record = dict(product)
        scraped_at = record.get("scraped_at") or self._now_iso()
        record["scraped_at"] = scraped_at
        product_id = self._product_id(record)
        record["id"] = product_id

        products.append(record)
        index[product_id] = {
            "name": record.get("name"),
            "price": record.get("price"),
            "category": record.get("category"),
            "source": record.get("source"),
            "scraped_at": scraped_at,
        }

        url = record.get("url")
        if url:
            seen_urls[url] = scraped_at

        self._dump_json(self.products_path, products)
        self._dump_json(self.index_path, index)
        self._dump_json(self.seen_urls_path, seen_urls)
        return True

    def query(self, category=None, max_price=None, attributes=None):
        """Return products matching all supplied filters."""
        products = self._load_json(self.products_path, [])
        wanted_attributes = self._attribute_list(attributes)
        results = []

        for product in products:
            if category is not None and product.get("category") != category:
                continue

            if max_price is not None:
                price = self._float_or_none(product.get("price"))
                if price is None or price > float(max_price):
                    continue

            if wanted_attributes:
                product_attributes = [
                    self._normalize_text(attribute)
                    for attribute in product.get("attributes", [])
                ]
                if not all(
                    self._normalize_text(attribute) in product_attributes
                    for attribute in wanted_attributes
                ):
                    continue

            results.append(dict(product))

        results.sort(
            key=lambda item: (
                self._float_or_zero(item.get("rating")),
                self._int_or_zero(item.get("review_count")),
            ),
            reverse=True,
        )
        return results

    def stats(self):
        """Return aggregate product statistics."""
        products = self._load_json(self.products_path, [])
        by_category = {}
        by_source = {}
        prices = []
        last_updated = ""

        for product in products:
            category = product.get("category") or "unknown"
            source = product.get("source") or "unknown"
            by_category[category] = by_category.get(category, 0) + 1
            by_source[source] = by_source.get(source, 0) + 1

            price = self._float_or_none(product.get("price"))
            if price is not None:
                prices.append(price)

            scraped_at = product.get("scraped_at") or ""
            if scraped_at > last_updated:
                last_updated = scraped_at

        return {
            "total_products": len(products),
            "by_category": by_category,
            "by_source": by_source,
            "price_range": self._price_range(prices),
            "last_updated": last_updated,
        }

    def needs_refresh(self, url, max_age_hours=24):
        """Return True when URL has not been crawled or is older than max age."""
        seen_urls = self._load_json(self.seen_urls_path, {})
        crawled_at = seen_urls.get(url)
        if not crawled_at:
            return True

        parsed = self._parse_datetime(crawled_at)
        if parsed is None:
            return True

        age = datetime.datetime.now(datetime.timezone.utc) - parsed
        return age.total_seconds() > (float(max_age_hours) * 3600.0)

    def export_for_engine(self, query_dict):
        """Query products and attach 64-dimensional vocabulary embeddings."""
        categories = self._engine_categories(query_dict)
        max_price = (
            query_dict.get("max_price")
            if query_dict.get("max_price") is not None
            else query_dict.get("price_max")
        )
        attributes = self._engine_attributes(
            query_dict.get("attributes")
            or query_dict.get("quality")
            or query_dict.get("quality_signals")
        )
        vocabulary = self._load_vocabulary()
        products = []
        for category in categories:
            products.extend(self.query(
                category=category,
                max_price=max_price,
                attributes=attributes,
            ))

        if attributes and not products:
            for category in categories:
                products.extend(self.query(
                    category=category,
                    max_price=max_price,
                ))

        products = self._dedupe_products(products)

        exported = []
        for product in products:
            item = dict(product)
            terms = [item.get("name", "")]
            terms.extend(item.get("attributes", []))
            item["embedding"] = self._average_embedding(vocabulary, terms)
            exported.append(item)

        return exported

    def _engine_categories(self, query_dict):
        tokens = {
            self._normalize_text(token)
            for token in query_dict.get("tokens", [])
        }
        categories = []
        category = query_dict.get("category")
        if category:
            categories.append(category)

        if tokens & {"hiking", "boot", "boots", "camping", "trail"}:
            categories.append("outdoor_gear")
        if tokens & {"running", "run", "shoe", "shoes", "sneaker", "sneakers", "boot", "boots"}:
            categories.append("footwear")
        if tokens & {"jacket", "shirt", "pants", "athletic"}:
            categories.append("clothing")
        if tokens & {"laptop", "battery", "charger", "headphones", "electronics"}:
            categories.append("electronics")

        if not categories:
            return [None]

        return self._dedupe_values(categories)

    def _engine_attributes(self, attributes):
        generic_quality = {
            "best",
            "cheap",
            "affordable",
            "budget",
            "good",
            "great",
            "premium",
            "quality",
            "top",
        }
        output = []
        for attribute in self._attribute_list(attributes):
            normalized = self._normalize_text(attribute)
            if not normalized or normalized in generic_quality:
                continue
            output.append(attribute)
        return output

    def _dedupe_products(self, products):
        seen = set()
        output = []
        for product in products:
            key = product.get("id") or self._product_id(product)
            if key in seen:
                continue
            seen.add(key)
            output.append(product)
        return output

    def _dedupe_values(self, values):
        seen = set()
        output = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            output.append(value)
        return output

    def _ensure_json_file(self, path, default):
        if os.path.exists(path):
            return
        self._dump_json(path, default)

    def _load_json(self, path, default):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    def _dump_json(self, path, data):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)

    def _load_vocabulary(self):
        with open(self.vocabulary_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _product_id(self, product):
        raw = "{name}{source}{price}".format(
            name=product.get("name", ""),
            source=product.get("source", ""),
            price=product.get("price", ""),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]

    def _name_source_key(self, name, source):
        return name + "|" + source

    def _name_similarity(self, left, right):
        if not left or not right:
            return 0.0
        common_chars = set(left) & set(right)
        return len(common_chars) / float(max(len(left), len(right)))

    def _average_embedding(self, vocabulary, terms):
        vectors = []
        for term in terms:
            for token in self._tokens(term):
                entry = vocabulary.get(token)
                if entry and isinstance(entry.get("embedding"), list):
                    embedding = entry["embedding"]
                    if len(embedding) >= 64:
                        vectors.append(embedding)

        if not vectors:
            return [0.0 for _ in range(64)]

        return [
            sum(vector[dimension] for vector in vectors) / len(vectors)
            for dimension in range(64)
        ]

    def _tokens(self, text):
        token = []
        output = []
        for character in str(text).lower():
            if character.isalnum():
                token.append(character)
            elif token:
                output.append("".join(token))
                token = []
        if token:
            output.append("".join(token))
        return output

    def _attribute_list(self, attributes):
        if not attributes:
            return []
        if isinstance(attributes, str):
            return [attributes]
        if isinstance(attributes, dict):
            return [key for key, value in attributes.items() if value]
        return list(attributes)

    def _normalize_text(self, value):
        return " ".join(self._tokens(value))

    def _float_or_none(self, value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _float_or_zero(self, value):
        result = self._float_or_none(value)
        return 0.0 if result is None else result

    def _int_or_zero(self, value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _price_range(self, prices):
        if not prices:
            return {"min": None, "max": None, "median": None}

        ordered = sorted(prices)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            median = ordered[middle]
        else:
            median = (ordered[middle - 1] + ordered[middle]) / 2.0

        return {
            "min": ordered[0],
            "max": ordered[-1],
            "median": median,
        }

    def _now_iso(self):
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def _parse_datetime(self, value):
        try:
            if isinstance(value, str) and value.endswith("Z"):
                value = value[:-1] + "+00:00"
            parsed = datetime.datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None

        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=datetime.timezone.utc)
        return parsed.astimezone(datetime.timezone.utc)


def _test_product(index, name, price, category, attributes, source, rating, reviews):
    return {
        "name": name,
        "price": price,
        "category": category,
        "attributes": attributes,
        "url": "https://{source}/product/{index}".format(source=source, index=index),
        "source": source,
        "rating": rating,
        "review_count": reviews,
        "scraped_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def _run_tests():
    storage = ProductStorage(data_dir="data/test_products_storage")
    storage._dump_json(storage.products_path, [])
    storage._dump_json(storage.index_path, {})
    storage._dump_json(storage.seen_urls_path, {})

    products = [
        _test_product(1, "Road Runner Mesh Shoe", 79.99, "footwear", ["running", "breathable", "lightweight"], "shoe.example", 4.7, 312),
        _test_product(2, "Trail Guard Hiking Boot", 129.0, "footwear", ["hiking", "waterproof", "leather"], "shoe.example", 4.4, 98),
        _test_product(3, "Gym Flex Trainer", 69.0, "footwear", ["gym", "cushioned", "synthetic"], "fit.example", 4.1, 45),
        _test_product(4, "City Runner Wide", 89.5, "footwear", ["running", "wide", "foam"], "fit.example", 4.8, 184),
        _test_product(5, "Rain Shell Jacket", 149.0, "clothing", ["waterproof", "lightweight", "breathable"], "outer.example", 4.6, 221),
        _test_product(6, "Office Stretch Chino", 54.0, "clothing", ["stretchy", "office casual"], "style.example", 4.2, 76),
        _test_product(7, "Thermal Base Layer", 42.0, "clothing", ["warm", "breathable"], "outer.example", 4.5, 134),
        _test_product(8, "Packable Down Vest", 88.0, "clothing", ["warm", "compact", "lightweight"], "style.example", 4.3, 59),
        _test_product(9, "Laptop Pro 14", 1299.99, "electronics", ["lightweight", "backlit", "good camera"], "tech.example", 4.7, 405),
        _test_product(10, "Noise Cancel Pods", 179.0, "electronics", ["noise canceling", "usb c"], "tech.example", 4.4, 988),
        _test_product(11, "Fast Charge Power Bank", 39.99, "electronics", ["fast charging", "small"], "gadget.example", 4.6, 330),
        _test_product(12, "Refurbished Tablet", 219.0, "electronics", ["refurbished", "long battery"], "gadget.example", 4.0, 64),
        _test_product(13, "Trail Daypack 22L", 74.0, "outdoor_gear", ["lightweight", "water resistant"], "trail.example", 4.8, 147),
        _test_product(14, "Two Person Tent", 199.0, "outdoor_gear", ["two person", "easy setup", "waterproof"], "trail.example", 4.5, 83),
        _test_product(15, "Compact Camp Stove", 58.0, "outdoor_gear", ["compact", "rechargeable"], "camp.example", 4.2, 122),
        _test_product(16, "Insulated Trek Bottle", 31.0, "outdoor_gear", ["durable", "lightweight"], "camp.example", 4.9, 711),
        _test_product(17, "Slim Travel Wallet", 28.0, "accessories", ["slim", "anti theft"], "carry.example", 4.4, 201),
        _test_product(18, "Minimal Laptop Sleeve", 36.0, "accessories", ["minimal", "water resistant"], "carry.example", 4.3, 89),
        _test_product(19, "Black Sport Watch", 115.0, "accessories", ["black", "durable"], "watch.example", 4.1, 53),
        _test_product(20, "Lightweight Tote Bag", 44.0, "accessories", ["lightweight", "small"], "carry.example", 4.6, 166),
    ]

    saved = [storage.save(product) for product in products]
    duplicate_saved = storage.save(products[0])
    footwear = storage.query(category="footwear", max_price=90, attributes=["running"])
    waterproof = storage.query(max_price=160, attributes=["waterproof"])
    exported = storage.export_for_engine({
        "category": "footwear",
        "price_max": 100,
        "quality": ["running"],
    })

    old_url = products[1]["url"]
    seen_urls = storage._load_json(storage.seen_urls_path, {})
    seen_urls[old_url] = (
        datetime.datetime.now(datetime.timezone.utc)
        - datetime.timedelta(hours=30)
    ).isoformat()
    storage._dump_json(storage.seen_urls_path, seen_urls)

    print("Saved products:", sum(1 for item in saved if item))
    print("Duplicate save returned:", duplicate_saved)
    print("Footwear under 90 with running:", [item["name"] for item in footwear])
    print("Waterproof under 160:", [item["name"] for item in waterproof])
    print("Stats:", json.dumps(storage.stats(), indent=2, sort_keys=True))
    print("Exported count:", len(exported))
    print("First export embedding dims:", len(exported[0]["embedding"]) if exported else 0)
    print("Needs refresh new URL:", storage.needs_refresh("https://new.example/product/1"))
    print("Needs refresh old URL:", storage.needs_refresh(old_url))
    print("Needs refresh fresh URL:", storage.needs_refresh(products[0]["url"]))


if __name__ == "__main__":
    _run_tests()
