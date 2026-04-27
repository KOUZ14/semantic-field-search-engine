"""Best Buy Products API adapter.

This module uses only the Python standard library plus local crawler helpers.
The Best Buy Products API is unusual because filters are not normal query
parameters. Instead, product conditions live in the URL path:

    /products(search=laptop,salePrice<=800,onlineAvailability=true)

The API key, response format, pagination, and selected fields remain normal
query parameters after the path. Keep those two parts separate when building
URLs, and never log the API key.
"""

import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from crawler.parser import ProductParser
from crawler.storage import ProductStorage


CATEGORY_IDS = {
    "footwear": None,
    "electronics": "abcat0500000",
    "home": "abcat0900000",
    "sports": None,
    "accessories": "abcat0700000",
}


class BestBuyAdapter:
    """Fetch, normalize, and store products from Best Buy's Products API."""

    SHOW_FIELDS = (
        "sku",
        "name",
        "salePrice",
        "regularPrice",
        "customerReviewAverage",
        "customerReviewCount",
        "url",
        "image",
        "shortDescription",
        "onlineAvailability",
        "features",
        "categoryPath",
    )

    def __init__(self, api_key, storage):
        self.api_key = api_key
        self.storage = storage
        self.base_url = "https://api.bestbuy.com/v1"
        self.parser = ProductParser()
        self.current_category = None
        self.last_saved_count = 0
        self.last_duplicate_count = 0

    def build_query(self, search_term, max_price=None, category_id=None, in_stock=True):
        """Return Best Buy's path-level custom query expression."""
        conditions = ["search=" + str(search_term)]
        if max_price is not None:
            conditions.append("salePrice<=" + str(max_price))
        if in_stock:
            conditions.append("onlineAvailability=true")
        if category_id:
            conditions.append("categoryPath.id=" + str(category_id))
        return "(" + ",".join(conditions) + ")"

    def search(self, search_term, max_price=None, category_id=None, page_size=50, page=1):
        """Search products and aggregate up to five pages of API results.

        Returns a response-shaped dictionary with a combined ``products`` list
        plus pagination metadata from the first and last page.
        """
        page_size = max(1, min(int(page_size), 100))
        page = max(1, int(page))
        query_string = self.build_query(search_term, max_price, category_id)

        first_page = self._fetch_page(query_string, page_size, page)
        if not first_page:
            return self._empty_search_result(query_string, page)

        products = self._product_list(first_page.get("products"))
        total_pages = self._int_or_zero(first_page.get("totalPages"))
        current_page = self._int_or_zero(first_page.get("currentPage")) or page
        last_page_data = first_page

        max_page = min(total_pages, page + 4)
        next_page = current_page + 1
        while total_pages > 1 and next_page <= max_page:
            page_data = self._fetch_page(query_string, page_size, next_page)
            if not page_data:
                break
            products.extend(self._product_list(page_data.get("products")))
            last_page_data = page_data
            next_page += 1

        result = dict(first_page)
        result["products"] = products
        result["firstPage"] = page
        result["currentPage"] = last_page_data.get("currentPage", current_page)
        result["fetchedPages"] = max(1, next_page - page)
        return result

    def parse_product(self, bb_product):
        """Convert a Best Buy API product into the standard product shape."""
        return {
            "name": bb_product.get("name") or "",
            "price": bb_product.get("salePrice") or bb_product.get("regularPrice"),
            "url": bb_product.get("url") or "",
            "image_url": bb_product.get("image"),
            "rating": bb_product.get("customerReviewAverage"),
            "review_count": bb_product.get("customerReviewCount"),
            "in_stock": bb_product.get("onlineAvailability", False),
            "source": "bestbuy.com",
            "attributes": self._extract_from_features(bb_product),
            "description": str(bb_product.get("shortDescription") or "")[:200],
            "scraped_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "data_freshness": "fresh",
        }

    def get_products(self, query, category, max_price=None):
        """Search Best Buy, save normalized products, and return saved count."""
        if category not in CATEGORY_IDS or CATEGORY_IDS[category] is None:
            print("Best Buy does not carry " + str(category) + ". Skipping.")
            self.last_saved_count = 0
            self.last_duplicate_count = 0
            return 0

        self.current_category = category
        response_data = self.search(query, max_price, CATEGORY_IDS.get(category))
        products = self._product_list(response_data.get("products"))
        saved_count = 0
        duplicate_count = 0

        for item in products:
            product = self.parse_product(item)
            product["category"] = category
            saved = self.storage.save(product)
            if saved:
                saved_count += 1
                status = "saved"
            else:
                duplicate_count += 1
                status = "duplicate"
            print(
                "{name} | ${price} | rating={rating} | reviews={reviews} | {status}".format(
                    name=product.get("name") or "(untitled)",
                    price=self._format_price(product.get("price")),
                    rating=self._format_missing(product.get("rating")),
                    reviews=self._format_missing(product.get("review_count")),
                    status=status,
                )
            )

        self.last_saved_count = saved_count
        self.last_duplicate_count = duplicate_count
        return saved_count

    def _fetch_page(self, query_string, page_size, page):
        params = {
            "apiKey": self.api_key,
            "format": "json",
            "pageSize": int(page_size),
            "page": int(page),
            "show": ",".join(self.SHOW_FIELDS),
        }
        encoded_query = urllib.parse.quote(query_string, safe="(),=.")
        url = self.base_url + "/products" + encoded_query + "?" + urllib.parse.urlencode(params)
        endpoint = "/v1/products" + query_string
        print(
            "API CALL GET "
            + endpoint
            + " params=format,pageSize,page,show page="
            + str(page)
        )
        return self._request_json(url, query_string, retry_429=True)

    def _request_json(self, url, query_string, retry_429=False):
        request = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw or "{}")
        except urllib.error.HTTPError as error:
            if error.code == 400:
                print("Best Buy bad query syntax: " + query_string)
                return None
            if error.code == 403:
                raise ValueError("Best Buy API key was rejected. Check BESTBUY_API_KEY.")
            if error.code == 404:
                return None
            if error.code == 429 and retry_429:
                print("Best Buy rate limit reached. Waiting 30s before retry.")
                time.sleep(30)
                return self._request_json(url, query_string, retry_429=False)
            if error.code == 503:
                print("Best Buy service unavailable. Skipping now; retry later.")
                return None

            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                "Best Buy API request failed with HTTP "
                + str(error.code)
                + ": "
                + body[:500]
            )
        except urllib.error.URLError as error:
            print("Best Buy API request failed: " + str(error.reason))
            return None
        except json.JSONDecodeError as error:
            print("Best Buy API returned invalid JSON: " + str(error))
            return None

    def _extract_from_features(self, bb_product):
        text_parts = []
        features = bb_product.get("features") or []
        if isinstance(features, list):
            for feature in features:
                if isinstance(feature, dict):
                    text = feature.get("feature")
                    if text:
                        text_parts.append(str(text))
                elif feature:
                    text_parts.append(str(feature))

        if bb_product.get("shortDescription"):
            text_parts.append(str(bb_product.get("shortDescription")))
        if bb_product.get("name"):
            text_parts.append(str(bb_product.get("name")))

        attributes = []
        seen = set()
        for text in text_parts:
            for attribute in self.parser.extract_attributes(text):
                if attribute in seen:
                    continue
                seen.add(attribute)
                attributes.append(attribute)
        return attributes

    def _empty_search_result(self, query_string, page):
        return {
            "products": [],
            "totalPages": 0,
            "currentPage": page,
            "fetchedPages": 0,
            "query": query_string,
        }

    def _product_list(self, value):
        if isinstance(value, list):
            return value
        return []

    def _int_or_zero(self, value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _float_or_none(self, value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _format_price(self, value):
        price = self._float_or_none(value)
        if price is None:
            return "unknown"
        return "{:.2f}".format(price)

    def _format_missing(self, value):
        if value is None:
            return "unknown"
        return str(value)


def _print_search_test(adapter):
    response = adapter.search("laptop", max_price=800, page_size=5)
    products = response.get("products") or []
    print("search('laptop', max_price=800, page_size=5) first product:")
    if products:
        print(json.dumps(products[0], indent=2, sort_keys=True))
    else:
        print("(no products)")


def _print_get_products_test(adapter, query, category, max_price):
    saved = adapter.get_products(query, category, max_price=max_price)
    print(
        "get_products "
        + repr(query)
        + " category="
        + repr(category)
        + ": saved="
        + str(saved)
        + " duplicates="
        + str(adapter.last_duplicate_count)
    )


def _print_electronics_query(storage):
    products = storage.query(category="electronics", max_price=800)
    top_three = products[:3]
    print("electronics under $800 count=" + str(len(products)))
    for product in top_three:
        print(
            "{name} | ${price} | rating={rating} | reviews={reviews}".format(
                name=product.get("name") or "(untitled)",
                price=product.get("price"),
                rating=product.get("rating"),
                reviews=product.get("review_count"),
            )
        )


def _run_tests():
    api_key = os.environ.get("BESTBUY_API_KEY")
    if not api_key:
        raise SystemExit("Set BESTBUY_API_KEY in the environment before running Best Buy tests.")

    storage = ProductStorage()
    adapter = BestBuyAdapter(api_key, storage)

    _print_search_test(adapter)
    _print_get_products_test(adapter, "laptop good battery", "electronics", 800)
    _print_get_products_test(adapter, "running shoe", "footwear", 80)
    _print_get_products_test(adapter, "air purifier", "home", 150)
    print("storage.stats():")
    print(json.dumps(storage.stats(), indent=2, sort_keys=True))
    _print_electronics_query(storage)


if __name__ == "__main__":
    _run_tests()
