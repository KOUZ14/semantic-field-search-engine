"""eBay Browse API adapter.

This module intentionally uses only the Python standard library. It talks to
eBay's client-credentials OAuth endpoint, searches Browse API item summaries,
normalizes those items into the crawler's product shape, and persists them
through the existing storage interface.
"""

import base64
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
    "footwear": "15709",
    "electronics": "177",
    "outdoor_gear": "63889",
    "clothing": "57988",
    "accessories": "169291",
    "home": "11700",
    "sports": "888",
    "beauty": "26395",
    "food": "14308",
    "other": "99",
}


class EbayAdapter:
    """Fetch and store products from eBay's Browse API."""

    def __init__(self, app_id, cert_id, storage):
        self.app_id = app_id
        self.cert_id = cert_id
        self.storage = storage
        self.base_url = "https://api.ebay.com/buy/browse/v1"
        self.token = None
        self.token_expiry = 0
        self.parser = ProductParser()
        self.current_category = None
        self.last_saved_count = 0
        self.last_duplicate_count = 0

    def fetch_token(self):
        """Fetch an application access token using OAuth client credentials.

        The client-credentials flow is for server-to-server access where the
        app, not an individual eBay user, is authenticating. eBay receives a
        Basic auth header containing base64(app_id:cert_id), validates those
        application credentials, and returns a short-lived bearer token for API
        calls. Never log the credentials or the returned token.
        """
        credentials = f"{self.app_id}:{self.cert_id}".encode("utf-8")
        encoded = base64.b64encode(credentials).decode("utf-8")
        body = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "scope": "https://api.ebay.com/oauth/api_scope",
            }
        ).encode("utf-8")
        url = "https://api.ebay.com/identity/v1/oauth2/token"
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": "Basic " + encoded,
        }

        print("API CALL POST /identity/v1/oauth2/token params=grant_type,scope")
        response_data, _headers, _status = self._request_json(
            "POST",
            url,
            headers=headers,
            data=body,
            retry_429=True,
        )

        token = response_data.get("access_token")
        if not token:
            raise RuntimeError("eBay token response did not include access_token")

        expires_in = int(response_data.get("expires_in", 0))
        self.token = str(token)
        self.token_expiry = time.time() + expires_in
        return self.token

    def get_token(self):
        """Return a valid bearer token, refreshing one minute before expiry."""
        if not self.token or time.time() > self.token_expiry - 60:
            self.fetch_token()
        return self.token

    def search(self, query, category=None, max_price=None, limit=50):
        """Search eBay item summaries and return raw itemSummaries records."""
        self.current_category = category
        items = []
        offset = 0
        page_limit = max(1, min(int(limit), 200))
        total = None

        while len(items) < 200:
            remaining = 200 - len(items)
            current_limit = min(page_limit, remaining)
            params = self._search_params(query, category, max_price, current_limit, offset)
            url = self.base_url + "/item_summary/search?" + urllib.parse.urlencode(params)
            print(
                "API CALL GET /buy/browse/v1/item_summary/search params="
                + self._param_summary(params)
            )
            headers = {
                "Authorization": "Bearer " + self.get_token(),
                "X-EBAY-C-MARKETPLACE-ID": "EBAY_US",
                "Content-Type": "application/json",
            }
            response_data, _headers, _status = self._request_json(
                "GET",
                url,
                headers=headers,
                retry_429=True,
            )

            page_items = response_data.get("itemSummaries") or []
            if not isinstance(page_items, list):
                page_items = []
            items.extend(page_items)

            total = self._int_or_none(response_data.get("total"))
            has_next = bool(response_data.get("next")) or self._warnings_have_next(
                response_data.get("warnings")
            )
            offset += current_limit

            if not page_items:
                break
            if len(items) >= 200:
                break
            if total is not None and offset >= total:
                break
            if not has_next and not (total is not None and total > offset):
                break

        return items[:200]

    def parse_item(self, item):
        """Convert one eBay item summary into the standard product dictionary."""
        title = str(item.get("title") or "")
        price = None
        price_data = item.get("price") or {}
        if isinstance(price_data, dict):
            price = self._float_or_none(price_data.get("value"))

        image = item.get("image") or {}
        image_url = image.get("imageUrl") if isinstance(image, dict) else None

        return {
            "name": title,
            "price": price,
            "url": str(item.get("itemWebUrl") or ""),
            "image_url": image_url,
            "rating": None,
            "review_count": None,
            "in_stock": "FIXED_PRICE" in item.get("buyingOptions", []),
            "source": "ebay.com",
            "category": self.current_category or self._derive_category(item),
            "attributes": self.parser.extract_attributes(title),
            "scraped_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "data_freshness": "fresh",
        }

    def get_products(self, query, category, max_price=None):
        """Search, normalize, store, and report newly saved products."""
        self.current_category = category
        self.get_token()
        items = self.search(query, category, max_price)
        saved_count = 0
        duplicate_count = 0

        for item in items:
            product = self.parse_item(item)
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

    def check_rate_limits(self, response_headers):
        """Sleep when eBay's remaining request budget is nearly exhausted."""
        remaining = self._int_or_none(response_headers.get("X-RateLimit-Remaining"))
        reset = self._int_or_none(response_headers.get("X-RateLimit-Reset"))
        if remaining is None or reset is None or remaining >= 10:
            return

        wait_seconds = max(0, reset - int(time.time()))
        print("Rate limit nearly reached. Waiting " + str(wait_seconds) + "s.")
        if wait_seconds > 0:
            time.sleep(wait_seconds)

    def _request_json(self, method, url, headers=None, data=None, retry_429=False):
        request = urllib.request.Request(
            url,
            data=data,
            headers=headers or {},
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read().decode("utf-8")
                self.check_rate_limits(response.headers)
                return json.loads(raw or "{}"), response.headers, response.status
        except urllib.error.HTTPError as error:
            if error.code == 429 and retry_429:
                print("HTTP 429 from eBay. Waiting 60s before retry.")
                time.sleep(60)
                return self._request_json(method, url, headers, data, retry_429=False)

            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                "eBay API request failed with HTTP "
                + str(error.code)
                + ": "
                + body[:500]
            )
        except urllib.error.URLError as error:
            raise RuntimeError("eBay API request failed: " + str(error.reason))
        except json.JSONDecodeError as error:
            raise RuntimeError("eBay API returned invalid JSON: " + str(error))

    def _search_params(self, query, category, max_price, limit, offset):
        params = {
            "q": query,
            "limit": int(limit),
            "filter": "conditions:{NEW}",
            "sort": "BEST_MATCH",
        }
        if category:
            category_id = CATEGORY_IDS.get(category)
            if category_id is None:
                category_id = CATEGORY_IDS["other"]
            params["category_ids"] = category_id
        if max_price is not None:
            params["filter"] = "price:[.." + str(max_price) + "],conditions:{NEW}"
        if offset:
            params["offset"] = int(offset)
        return params

    def _warnings_have_next(self, warnings):
        if not warnings:
            return False
        try:
            return "next" in json.dumps(warnings).lower()
        except (TypeError, ValueError):
            return False

    def _derive_category(self, item):
        category_path = item.get("categoryPath") or ""
        category_text = str(category_path).lower()
        if "shoe" in category_text or "sneaker" in category_text or "boot" in category_text:
            return "footwear"
        if "computer" in category_text or "laptop" in category_text:
            return "electronics"
        if "sport" in category_text:
            return "sports"
        if "clothing" in category_text or "apparel" in category_text:
            return "clothing"
        if "home" in category_text:
            return "home"
        return "other"

    def _param_summary(self, params):
        safe = {}
        for key, value in params.items():
            safe[key] = value
        return urllib.parse.urlencode(safe)

    def _int_or_none(self, value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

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


def _print_token_test(adapter):
    token = adapter.fetch_token()
    expiry = datetime.datetime.fromtimestamp(
        adapter.token_expiry,
        datetime.timezone.utc,
    ).isoformat()
    print("fetch_token: token_length=" + str(len(token)) + " expiry=" + expiry)


def _print_search_test(adapter):
    items = adapter.search("running shoe", "footwear", max_price=80, limit=10)
    print("search running shoe first item:")
    if items:
        print(json.dumps(items[0], indent=2, sort_keys=True))
    else:
        print("(no items)")


def _print_get_products_test(adapter, query, category, max_price):
    saved = adapter.get_products(query, category, max_price=max_price)
    print(
        "get_products "
        + repr(query)
        + ": saved="
        + str(saved)
        + " duplicates="
        + str(adapter.last_duplicate_count)
    )


def _run_tests():
    app_id = os.environ.get("EBAY_APP_ID")
    cert_id = os.environ.get("EBAY_CERT_ID")
    if not app_id or not cert_id:
        raise SystemExit(
            "Set EBAY_APP_ID and EBAY_CERT_ID in the environment before running eBay tests."
        )

    storage = ProductStorage()
    adapter = EbayAdapter(app_id, cert_id, storage)

    _print_token_test(adapter)
    _print_search_test(adapter)
    _print_get_products_test(adapter, "running shoe", "footwear", 80)
    _print_get_products_test(adapter, "waterproof hiking boot", "outdoor_gear", 120)
    _print_get_products_test(adapter, "laptop", "electronics", 800)

    print("storage.stats():")
    print(json.dumps(storage.stats(), indent=2, sort_keys=True))


if __name__ == "__main__":
    _run_tests()
