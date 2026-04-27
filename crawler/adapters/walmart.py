"""Walmart Open API adapter.

This module uses only the Python standard library plus local crawler helpers.
It searches Walmart affiliate product results, normalizes returned items into
the crawler's product shape, and persists them through ProductStorage.
"""

import base64
import datetime
import hashlib
import hmac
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
    "footwear": "5438",
    "electronics": "3944",
    "clothing": "5438",
    "home": "4044",
    "sports": "4125",
    "beauty": "1085666",
    "food": "976759",
    "outdoor_gear": "4125",
}


class WalmartAdapter:
    """Fetch, normalize, and store products from Walmart's affiliate API."""

    def __init__(self, consumer_id, private_key, storage):
        self.consumer_id = consumer_id
        self.private_key = private_key
        self.storage = storage
        self.base_url = (
            "https://developer.api.walmart.com/api-proxy/service/affil/product/v2"
        )
        self.parser = ProductParser()
        self.current_category = None
        self.last_saved_count = 0
        self.last_duplicate_count = 0

    def sign_request(self, url):
        """Return signed Walmart request headers.

        HMAC-SHA256 creates a keyed digest of the message using the shared
        private key. Walmart requires this signature so the API can verify that
        the request came from the holder of the private key and that the signed
        timestamp is current. The URL argument is accepted for the adapter API,
        but Walmart's provided string-to-sign uses only consumer id and time.
        """
        del url
        timestamp_ms = str(int(time.time() * 1000))
        message = f"{self.consumer_id}\n{timestamp_ms}\n"
        signature = hmac.new(
            self.private_key.encode(),
            message.encode(),
            hashlib.sha256,
        ).digest()
        sig_b64 = base64.b64encode(signature).decode()

        return {
            "WM_CONSUMER.ID": self.consumer_id,
            "WM_TIMESTAMP": timestamp_ms,
            "WM_SEC.AUTH_SIGNATURE": sig_b64,
            "WM_SEC.KEY_VERSION": "1",
            "WM_SHOW_LOOKUP_ERROR": "false",
            "Accept": "application/json",
        }

    def search(self, query, max_price=None, num_items=25, category_id=None):
        """Search Walmart products and return raw item dictionaries."""
        params = {
            "query": query,
            "numItems": int(num_items),
            "format": "json",
            "responseGroup": "base",
        }
        if category_id:
            params["categoryId"] = category_id

        url = self.base_url + "/search?" + urllib.parse.urlencode(params)
        print(
            "API CALL GET /api-proxy/service/affil/product/v2/search params="
            + self._param_summary(params)
        )
        response_data = self._request_json(url)
        items = self._item_list(response_data.get("items"))

        if max_price is None:
            return items

        max_price_float = self._float_or_none(max_price)
        if max_price_float is None:
            return items

        filtered = []
        for item in items:
            sale_price = self._float_or_none(item.get("salePrice"))
            if sale_price is not None and sale_price <= max_price_float:
                filtered.append(item)
        return filtered

    def parse_item(self, item):
        """Convert one Walmart API item into the standard product dictionary."""
        name = str(item.get("name") or "")
        short_description = str(item.get("shortDescription") or "")
        price = item.get("salePrice")
        if price is None:
            price = item.get("msrp")

        return {
            "name": name,
            "price": price,
            "url": str(item.get("productUrl") or ""),
            "image_url": item.get("largeImage"),
            "rating": item.get("customerRating"),
            "review_count": item.get("numReviews"),
            "in_stock": item.get("availableOnline", False),
            "source": "walmart.com",
            "attributes": self.parser.extract_attributes(name + " " + short_description),
            "scraped_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "data_freshness": "fresh",
        }

    def get_products(self, query, category, max_price=None):
        """Search Walmart, save normalized products, and return saved count."""
        self.current_category = category
        category_id = CATEGORY_IDS.get(category)
        items = self.search(query, max_price=max_price, num_items=25, category_id=category_id)
        saved_count = 0
        duplicate_count = 0

        for item in items:
            product = self.parse_item(item)
            product["category"] = category
            saved = self.storage.save(product)
            if saved:
                saved_count += 1
                status = "saved"
            else:
                duplicate_count += 1
                status = "duplicate"
            print(
                "{name} | ${price} | {source} | {status}".format(
                    name=product.get("name") or "(untitled)",
                    price=self._format_price(product.get("price")),
                    source=product.get("source") or "",
                    status=status,
                )
            )

        self.last_saved_count = saved_count
        self.last_duplicate_count = duplicate_count
        return saved_count

    def _request_json(self, url):
        headers = self.sign_request(url)
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw or "{}")
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                "Walmart API request failed with HTTP "
                + str(error.code)
                + ": "
                + body[:500]
            )
        except urllib.error.URLError as error:
            raise RuntimeError("Walmart API request failed: " + str(error.reason))
        except json.JSONDecodeError as error:
            raise RuntimeError("Walmart API returned invalid JSON: " + str(error))

    def _item_list(self, value):
        if isinstance(value, list):
            return value
        return []

    def _param_summary(self, params):
        safe = {}
        for key, value in params.items():
            safe[key] = value
        return urllib.parse.urlencode(safe)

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


def _print_signing_test(adapter):
    headers = adapter.sign_request(adapter.base_url + "/search")
    required = {
        "WM_CONSUMER.ID",
        "WM_TIMESTAMP",
        "WM_SEC.AUTH_SIGNATURE",
        "WM_SEC.KEY_VERSION",
        "WM_SHOW_LOOKUP_ERROR",
        "Accept",
    }
    print("sign_request header keys:")
    print(json.dumps(sorted(headers.keys()), indent=2))
    missing = sorted(required - set(headers.keys()))
    if missing:
        raise RuntimeError("Missing Walmart headers: " + ", ".join(missing))
    print("all required Walmart headers present")


def _print_search_test(adapter):
    items = adapter.search("running shoe", max_price=80, num_items=10)
    print("search('running shoe', max_price=80, num_items=10) first item:")
    if items:
        print(json.dumps(items[0], indent=2, sort_keys=True))
    else:
        print("(no items)")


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
    products = adapter.storage.query(category=category, max_price=max_price)
    print("saved products with prices:")
    for product in products:
        if product.get("source") != "walmart.com":
            continue
        print(
            "{name} | ${price}".format(
                name=product.get("name") or "(untitled)",
                price=adapter._format_price(product.get("price")),
            )
        )


def _run_tests():
    consumer_id = os.environ.get("WALMART_CONSUMER_ID")
    private_key = os.environ.get("WALMART_PRIVATE_KEY")
    if not consumer_id or not private_key:
        raise SystemExit(
            "Set WALMART_CONSUMER_ID and WALMART_PRIVATE_KEY in the environment "
            "before running Walmart tests."
        )

    storage = ProductStorage()
    adapter = WalmartAdapter(consumer_id, private_key, storage)

    _print_signing_test(adapter)
    _print_search_test(adapter)
    _print_get_products_test(adapter, "running shoe", "footwear", 80)
    _print_get_products_test(adapter, "laptop", "electronics", 500)
    _print_get_products_test(adapter, "air purifier", "home", 100)

    print("storage.stats():")
    print(json.dumps(storage.stats(), indent=2, sort_keys=True))


if __name__ == "__main__":
    _run_tests()
