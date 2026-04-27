"""Common Crawl adapter for product extraction.

Common Crawl is useful for product discovery because it lets us read archived
HTML snapshots from its public web crawl instead of making requests to retailer
sites directly. The index tells us which compressed WARC file contains a URL,
and the byte range lets us fetch only the relevant record.
"""

import datetime
import gzip
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


class CommonCrawlAdapter:
    """Fetch archived pages from Common Crawl and parse products from them."""

    COLLINFO_URL = "https://index.commoncrawl.org/collinfo.json"
    BASE_INDEX_URL = "https://index.commoncrawl.org"
    BASE_DATA_URL = "https://data.commoncrawl.org"

    CATEGORY_KEYWORDS = {
        "footwear": ["running-shoes", "sneakers", "shoe", "shoes", "boots"],
        "electronics": ["laptops", "notebook-computers", "laptop", "computers"],
        "outdoor_gear": ["hiking-boots", "trail-shoes", "hiking", "boots"],
        "clothing": ["jackets", "rain-jackets", "insulated-jackets", "pants", "shirts"],
    }

    CATEGORY_DOMAINS = {
        "footwear": ["*.zappos.com"],
        "electronics": ["bestbuy.com", "*.com"],
        "outdoor_gear": ["rei.com", "*.com"],
        "clothing": ["patagonia.com", "rei.com", "thenorthface.com", "columbia.com", "*.com"],
    }

    def __init__(self, parser, storage):
        self.parser = parser
        self.storage = storage
        self.base_index_url = self.BASE_INDEX_URL
        self.current_index = self._fetch_latest_index_id()
        self.last_pages_fetched = 0
        self.last_products_extracted = 0
        self.last_records_fetched = []
        self.last_page_reports = []

    def search_index(self, url_pattern, max_results=100):
        """Return Common Crawl index records for url_pattern, newest first."""
        query_pattern = self._common_crawl_query_pattern(url_pattern)
        params = urllib.parse.urlencode(
            {
                "url": query_pattern,
                "output": "json",
                "limit": int(max_results),
            }
        )
        url = (
            self.base_index_url
            + "/"
            + urllib.parse.quote(self.current_index, safe="")
            + "-index?"
            + params
        )

        records = []
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "SemanticFieldSearchEngine/1.0"},
        )
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    for line in response:
                        line = line.strip()
                        if not line:
                            continue
                        record = json.loads(line.decode("utf-8"))
                        self._coerce_range_fields(record)
                        records.append(record)
                break
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    break
                print("Common Crawl index search failed: HTTP " + str(error.code))
            except urllib.error.URLError as error:
                print("Common Crawl index search failed: " + str(error.reason))
            except http.client.RemoteDisconnected:
                print("Common Crawl index search failed: remote disconnected")
            if attempt < 3:
                time.sleep(1)

        records.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
        return records

    def fetch_from_warc(self, record):
        """Fetch one archived WARC record and return its decoded HTML body.

        WARC (Web ARChive) is the standard container format used by web-scale
        crawlers to preserve HTTP requests/responses plus metadata. Common Crawl
        stores many WARC records in large gzip files on S3; index records expose
        filename, offset, and length so clients can request just one compressed
        record with an HTTP Range request.
        """
        compressed = self._fetch_warc_bytes(record)
        if compressed is None:
            return None

        try:
            warc_record = gzip.decompress(compressed)
        except OSError:
            return None

        return self._extract_html_from_warc_record(warc_record)

    def get_products(self, category, url_patterns, max_pages=50):
        """Search archived category pages, parse products, and persist them."""
        total_saved = 0
        pages_fetched = 0
        products_extracted = 0
        selected_records = []
        seen_record_keys = set()

        for url_pattern in url_patterns:
            remaining = int(max_pages) - len(selected_records)
            if remaining <= 0:
                break

            records = self.search_index(url_pattern, max_results=max(remaining * 10, 100))
            print("INDEX_PATTERN " + url_pattern + " records=" + str(len(records)))
            records = self._filter_records_for_category(category, records)
            print("INDEX_PATTERN_FILTERED " + url_pattern + " records=" + str(len(records)))
            for record in records:
                key = self._record_key(record)
                if key in seen_record_keys:
                    continue
                seen_record_keys.add(key)
                selected_records.append(record)
                if len(selected_records) >= int(max_pages):
                    break

        self.last_page_reports = []
        for index, record in enumerate(selected_records, 1):
            html = self.fetch_from_warc(record)
            pages_fetched += 1
            page_type = "unknown"
            products = []
            if html:
                page_type = self.detect_page_type(html)
                products = self.parser.parse(html, record.get("url", ""))
                if not products:
                    products = self._extract_zappos_products(html, record.get("url", ""))
                products_extracted += len(products)
                for product in products:
                    product["category"] = category
                    if self.storage.save(product):
                        total_saved += 1

            print(
                "Record "
                + str(index)
                + ": "
                + record.get("url", "")
                + " | Page type: "
                + page_type
                + " | Products found: "
                + str(len(products))
            )
            if not products:
                print("HTML_PREVIEW " + ((html or "")[:200]).replace("\n", " "))

            self.last_page_reports.append(
                {
                    "url": record.get("url", ""),
                    "page_type": page_type,
                    "products_found": len(products),
                }
            )

        self.last_records_fetched = selected_records
        self.last_pages_fetched = pages_fetched
        self.last_products_extracted = products_extracted
        return total_saved

    def debug_warc_record(self, record):
        """Print WARC, HTTP, body, and JSON-LD sections for one archive record."""
        compressed = self._fetch_warc_bytes(record)
        if compressed is None:
            return {}

        try:
            warc_record = gzip.decompress(compressed)
        except OSError:
            return {}

        sections = self._split_warc_sections(warc_record)
        if sections is None:
            return {}

        warc_header, http_header_bytes, body = sections
        http_header = http_header_bytes.decode("iso-8859-1", errors="replace")
        decoded_body = self._decode_http_body(http_header, body)
        html = decoded_body.decode(self._detect_encoding(http_header, decoded_body), errors="replace")
        json_ld_blocks = self._extract_json_ld_blocks(html)

        print("=== WARC HEADER ===")
        print(warc_header.decode("iso-8859-1", errors="replace"))
        print("=== HTTP RESPONSE HEADER ===")
        print(http_header)
        print("=== HTML BODY (first 1000 chars) ===")
        print(html[:1000])
        print("=== JSON-LD BLOCKS FOUND ===")
        if json_ld_blocks:
            for block in json_ld_blocks:
                print(block)
        else:
            print("(none)")

        return {
            "warc_header": warc_header.decode("iso-8859-1", errors="replace"),
            "http_header": http_header,
            "html_preview": html[:1000],
            "json_ld_blocks": json_ld_blocks,
            "html": html,
        }

    def build_patterns(self, category, keywords):
        """Build focused Common Crawl URL patterns from category and keywords."""
        category = str(category or "").strip().lower()
        normalized_keywords = self._normalize_keywords(keywords)
        category_keywords = self.CATEGORY_KEYWORDS.get(category, [])
        all_keywords = self._unique(category_keywords + normalized_keywords)
        domains = self.CATEGORY_DOMAINS.get(category, ["*.com"])

        patterns = []
        if category == "footwear":
            patterns.extend(
                [
                    "com,zappos)/product/*",
                    "com,zappos)/c/*shoe*",
                    "com,zappos)/*running*",
                    "com,zappos)/*",
                ]
            )
        elif category == "electronics":
            patterns.extend(
                [
                    "*.com/*/laptops*",
                    "*.com/*/notebook-computers*",
                    "bestbuy.com/site/laptops*",
                    "*.com/collections/laptops*",
                ]
            )
        elif category == "outdoor_gear":
            patterns.extend(
                [
                    "*.com/*/hiking-boots*",
                    "*.com/*/trail-shoes*",
                    "rei.com/category/hiking-boots*",
                ]
            )
        elif category == "clothing":
            patterns.extend(
                [
                    "*.com/*/jackets*",
                    "*.com/*/rain-jackets*",
                    "*.com/*/insulated-jackets*",
                    "patagonia.com/shop/category/jackets*",
                    "rei.com/c/rain-jackets*",
                    "rei.com/c/insulated-jackets*",
                    "thenorthface.com/*/jackets-and-vests*",
                    "columbia.com/c/jackets*",
                ]
            )

        for keyword in all_keywords:
            for domain in domains:
                patterns.append(domain + "/*/" + keyword + "*")
                patterns.append(domain + "/collections/" + keyword + "*")
                patterns.append(domain + "/category/" + keyword + "*")

        category_slug = category.replace("_", "-")
        if category_slug:
            for keyword in normalized_keywords:
                patterns.append("*.com/*/" + category_slug + "-" + keyword + "*")

        return self._unique(patterns)

    def get_latest_for_url(self, url):
        """Return HTML for the newest archived snapshot of a specific URL."""
        records = self.search_index(url, max_results=10)
        if not records:
            return None
        return self.fetch_from_warc(records[0])

    def _fetch_latest_index_id(self):
        collections = self.fetch_crawl_info()
        if not collections:
            raise RuntimeError("No Common Crawl index collections available")
        collections.sort(key=lambda item: self._crawl_sort_key(item.get("id", "")), reverse=True)
        return collections[0]["id"]

    def fetch_crawl_info(self):
        request = urllib.request.Request(
            self.COLLINFO_URL,
            headers={"User-Agent": "SemanticFieldSearchEngine/1.0"},
        )
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return json.loads(response.read().decode("utf-8"))
            except (urllib.error.URLError, http.client.RemoteDisconnected):
                if attempt == 3:
                    raise
                time.sleep(1)
        return []

    def _fetch_warc_bytes(self, record):
        filename = record.get("filename")
        offset = self._int_value(record.get("offset"))
        length = self._int_value(record.get("length"))
        if not filename or offset is None or length is None or length <= 0:
            return None

        start = offset
        end = offset + length - 1
        url = self.BASE_DATA_URL + "/" + filename
        byte_range = "bytes=" + str(start) + "-" + str(end)
        print(
            "WARC_FETCH "
            + self._now_iso()
            + " url="
            + url
            + " range="
            + byte_range
        )

        request = urllib.request.Request(
            url,
            headers={
                "Range": byte_range,
                "User-Agent": "SemanticFieldSearchEngine/1.0",
            },
        )
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                print("WARC fetch failed: HTTP " + str(error.code) + " " + url)
            except urllib.error.URLError as error:
                print("WARC fetch failed: " + str(error.reason) + " " + url)
            except http.client.RemoteDisconnected:
                print("WARC fetch failed: remote disconnected " + url)
            if attempt < 3:
                time.sleep(1)
        return None

    def _extract_html_from_warc_record(self, warc_record):
        sections = self._split_warc_sections(warc_record)
        if sections is None:
            return None

        _, http_header_bytes, body = sections
        http_headers = http_header_bytes.decode("iso-8859-1", errors="replace")
        body = self._decode_http_body(http_headers, body)
        encoding = self._detect_encoding(http_headers, body)
        return body.decode(encoding, errors="replace")

    def _split_warc_sections(self, warc_record):
        after_warc_header = self._split_once(warc_record, b"\r\n\r\n")
        if after_warc_header is None:
            after_warc_header = self._split_once(warc_record, b"\n\n")
        if after_warc_header is None:
            return None

        warc_header, http_response = after_warc_header
        http_parts = self._split_once(http_response, b"\r\n\r\n")
        if http_parts is None:
            http_parts = self._split_once(http_response, b"\n\n")
        if http_parts is None:
            return None
        return (warc_header, http_parts[0], http_parts[1])

    def _decode_http_body(self, http_headers, body):
        header_text = http_headers.lower()
        if "transfer-encoding: chunked" in header_text:
            body = self._decode_chunked_body(body)
        if "content-encoding: gzip" in header_text:
            try:
                body = gzip.decompress(body)
            except OSError:
                pass
        return body

    def _decode_chunked_body(self, body):
        decoded = bytearray()
        index = 0
        while index < len(body):
            line_end = body.find(b"\r\n", index)
            separator_length = 2
            if line_end == -1:
                line_end = body.find(b"\n", index)
                separator_length = 1
            if line_end == -1:
                break

            size_text = body[index:line_end].split(b";", 1)[0].strip()
            try:
                size = int(size_text, 16)
            except ValueError:
                return bytes(body)
            index = line_end + separator_length
            if size == 0:
                break
            decoded.extend(body[index : index + size])
            index += size
            if body[index : index + 2] == b"\r\n":
                index += 2
            elif body[index : index + 1] == b"\n":
                index += 1
        return bytes(decoded)

    def detect_page_type(self, html):
        json_ld_blocks = self._extract_json_ld_blocks(html)
        product_block_count = 0
        for block in json_ld_blocks:
            if '"ItemList"' in block or "'ItemList'" in block or "ItemList" in block:
                return "category"
            if '"Product"' in block or "'Product'" in block or "Product" in block:
                product_block_count += 1
        if product_block_count > 1:
            return "category"
        if product_block_count == 1:
            return "product"
        if re.search(r"/product/|/p/|productId|styleId", html, re.IGNORECASE):
            if re.search(r"product-grid|search-result|itemListElement|products", html, re.IGNORECASE):
                return "category"
            return "product"
        return "unknown"

    def _common_crawl_query_pattern(self, url_pattern):
        """Convert user-facing SURT patterns to CDX URL wildcard patterns.

        Common Crawl records include SURT urlkeys, but this CDX endpoint accepts
        URL-style patterns in the ``url`` parameter. We keep SURT patterns in the
        public builder because they are useful to reason about, then convert them
        at query time so the endpoint returns records.
        """
        pattern = str(url_pattern)
        match = re.match(r"^([a-z0-9,.-]+)\)(.*)$", pattern, re.IGNORECASE)
        if not match:
            return pattern
        surt_host = match.group(1)
        path = match.group(2) or "/*"
        labels = [part for part in surt_host.split(",") if part]
        labels.reverse()
        host = ".".join(labels)
        if path == "/*" or path == "*":
            return "*." + host + "/*"
        if not path.startswith("/"):
            path = "/" + path
        return "*." + host + path

    def _filter_records_for_category(self, category, records):
        if category != "footwear":
            return records

        filtered = []
        for record in records:
            url = record.get("url", "").lower()
            filename = record.get("filename", "")
            if "/robotstxt/" in filename or "/crawldiagnostics/" in filename:
                continue
            if "zappos.com" not in url:
                continue
            if self._zappos_url_looks_productive(url):
                filtered.append(record)
        return filtered

    def _zappos_url_looks_productive(self, url):
        path = urllib.parse.urlparse(url).path.lower()
        if not path or path in ("/", "/robots.txt"):
            return False
        bad_parts = (
            "/login",
            "/cart",
            "/checkout",
            "/account",
            "/accessibility",
            "/terms",
            "/privacy",
        )
        if any(part in path for part in bad_parts):
            return False
        good_words = ("shoe", "shoes", "sneaker", "running", "boot", "boots", "product", "/c/")
        return any(word in path for word in good_words)

    def _extract_zappos_products(self, html, source_url):
        products = []
        products.extend(self._extract_zappos_json_ld_products(html, source_url))
        if products:
            return self._dedupe_products(products)

        products.extend(self._extract_initial_state_products(html, source_url))
        if products:
            return self._dedupe_products(products)

        products.extend(self._extract_meta_product(html, source_url))
        if products:
            return self._dedupe_products(products)

        products.extend(self._extract_products_from_html_windows(html, source_url))
        return self._dedupe_products(products)

    def _extract_zappos_json_ld_products(self, html, source_url):
        products = []
        for block in self._extract_json_ld_blocks(html):
            try:
                data = json.loads(block)
            except (json.JSONDecodeError, ValueError):
                continue
            products.extend(self._json_data_to_products(data, source_url))
        return products

    def _extract_json_ld_blocks(self, html):
        pattern = re.compile(
            r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
            re.DOTALL | re.IGNORECASE,
        )
        return [match.group(1).strip() for match in pattern.finditer(html)]

    def _extract_initial_state_products(self, html, source_url):
        products = []
        patterns = (
            r"window\.__INITIAL_STATE__\s*=\s*(\{.+?\});",
            r"var\s+__NUXT__\s*=\s*(\{.+?\});",
            r"window\.__NUXT__\s*=\s*(\{.+?\});",
        )
        for pattern in patterns:
            match = re.search(pattern, html, re.DOTALL)
            if not match:
                continue
            try:
                data = json.loads(match.group(1))
            except (json.JSONDecodeError, ValueError):
                continue
            products.extend(self._json_data_to_products(data, source_url))
        return products

    def _json_data_to_products(self, data, source_url, depth=0):
        if depth > 12:
            return []
        products = []
        if isinstance(data, list):
            for item in data:
                products.extend(self._json_data_to_products(item, source_url, depth + 1))
            return products
        if not isinstance(data, dict):
            return products

        item_type = data.get("@type", "")
        if isinstance(item_type, list):
            item_type = " ".join(str(value) for value in item_type)
        if "Product" in str(item_type) or self._dict_looks_like_product(data):
            product = self._dict_to_product(data, source_url)
            if product:
                products.append(product)
        elif "ItemList" in str(item_type) or "OfferCatalog" in str(item_type):
            for element in data.get("itemListElement", []):
                item = element.get("item", element) if isinstance(element, dict) else element
                products.extend(self._json_data_to_products(item, source_url, depth + 1))

        for value in data.values():
            if isinstance(value, (dict, list)):
                products.extend(self._json_data_to_products(value, source_url, depth + 1))
        return products

    def _dict_looks_like_product(self, data):
        keys = set(data.keys())
        name_keys = {"name", "productName", "displayName", "productTitle", "brandName"}
        id_keys = {"productId", "styleId", "sku", "asin", "stockId"}
        price_keys = {"price", "currentPrice", "salePrice", "originalPrice", "regularPrice"}
        url_keys = {"url", "productUrl", "href"}
        return bool(keys & name_keys) and bool(keys & (id_keys | price_keys | url_keys))

    def _dict_to_product(self, data, source_url):
        name = (
            data.get("name")
            or data.get("productName")
            or data.get("displayName")
            or data.get("productTitle")
            or ""
        )
        if isinstance(name, dict):
            name = name.get("text", "")
        if not name:
            return None

        offers = data.get("offers", {})
        if isinstance(offers, list):
            offers = offers[0] if offers else {}
        price_raw = (
            data.get("price")
            or data.get("currentPrice")
            or data.get("salePrice")
            or data.get("regularPrice")
        )
        if price_raw is None and isinstance(offers, dict):
            price_raw = offers.get("price") or offers.get("lowPrice")
        price = self.parser.extract_price(str(price_raw)) if price_raw is not None else None

        url = data.get("url") or data.get("productUrl") or data.get("href") or source_url
        if isinstance(url, dict):
            url = url.get("url", "")
        if url and not str(url).startswith("http"):
            url = urllib.parse.urljoin(source_url, str(url))

        image = data.get("image") or data.get("imageUrl") or data.get("thumbnailImageUrl")
        if isinstance(image, list):
            image = image[0] if image else None
        if isinstance(image, dict):
            image = image.get("url")

        return {
            "name": str(name).strip(),
            "price": price,
            "url": str(url),
            "image_url": str(image) if image else None,
            "attributes": self.parser.extract_attributes(str(name)),
            "rating": None,
            "review_count": None,
            "in_stock": True,
            "source": urllib.parse.urlparse(source_url).netloc.lower(),
            "scraped_at": self._now_iso(),
        }

    def _extract_meta_product(self, html, source_url):
        meta = {}
        pattern = re.compile(r"<meta\s+([^>]+)>", re.IGNORECASE)
        for match in pattern.finditer(html):
            attrs = self._parse_attrs(match.group(1))
            key = attrs.get("property") or attrs.get("name")
            content = attrs.get("content")
            if key and content:
                meta[key.lower()] = content

        name = meta.get("og:title") or meta.get("twitter:title")
        if not name:
            return []
        price = self.parser.extract_price(meta.get("product:price:amount", ""))
        url = meta.get("og:url") or source_url
        return [
            {
                "name": name,
                "price": price,
                "url": url,
                "image_url": meta.get("og:image"),
                "attributes": self.parser.extract_attributes(name),
                "rating": None,
                "review_count": None,
                "in_stock": True,
                "source": urllib.parse.urlparse(source_url).netloc.lower(),
                "scraped_at": self._now_iso(),
            }
        ]

    def _extract_products_from_html_windows(self, html, source_url):
        products = []
        for match in re.finditer(r"\$[0-9][0-9,]*(?:\.[0-9]{2})?", html):
            start = max(0, match.start() - 300)
            end = min(len(html), match.end() + 300)
            window = html[start:end]
            text = re.sub(r"<[^>]+>", " ", window)
            text = re.sub(r"\s+", " ", text).strip()
            words = text.split()
            if len(words) < 3:
                continue
            name = " ".join(words[: min(10, len(words))])
            if not any(word in name.lower() for word in ("shoe", "sneaker", "boot", "running")):
                continue
            products.append(
                {
                    "name": name,
                    "price": self.parser.extract_price(match.group(0)),
                    "url": source_url,
                    "image_url": None,
                    "attributes": self.parser.extract_attributes(name),
                    "rating": None,
                    "review_count": None,
                    "in_stock": True,
                    "source": urllib.parse.urlparse(source_url).netloc.lower(),
                    "scraped_at": self._now_iso(),
                }
            )
        return products

    def _parse_attrs(self, raw_attrs):
        attrs = {}
        pattern = re.compile(r"([a-zA-Z_:.-]+)\s*=\s*(['\"])(.*?)\2", re.DOTALL)
        for match in pattern.finditer(raw_attrs):
            attrs[match.group(1).lower()] = match.group(3)
        return attrs

    def _dedupe_products(self, products):
        deduped = []
        seen = set()
        for product in products:
            key = (product.get("name", "").lower(), product.get("url", "").lower())
            if not key[0] or key in seen:
                continue
            seen.add(key)
            deduped.append(product)
        return deduped

    def _record_key(self, record):
        return (
            record.get("url", ""),
            str(record.get("timestamp", "")),
            record.get("filename", ""),
            str(record.get("offset", "")),
        )

    def _detect_encoding(self, headers, body):
        for line in headers.splitlines():
            lower = line.lower()
            if "content-type:" not in lower or "charset=" not in lower:
                continue
            return line.split("charset=", 1)[1].split(";", 1)[0].strip().strip("\"'")

        head = body[:4096].decode("ascii", errors="ignore").lower()
        marker = "charset="
        index = head.find(marker)
        if index != -1:
            value = head[index + len(marker) : index + len(marker) + 40]
            value = value.split('"', 1)[0].split("'", 1)[0].split(">", 1)[0]
            value = value.split(" ", 1)[0].strip()
            if value:
                return value
        return "utf-8"

    def _coerce_range_fields(self, record):
        for key in ("offset", "length"):
            value = self._int_value(record.get(key))
            if value is not None:
                record[key] = value

    def _normalize_keywords(self, keywords):
        if keywords is None:
            return []
        normalized = []
        for keyword in keywords:
            text = str(keyword).strip().lower().replace("_", "-")
            text = "-".join(part for part in text.split() if part)
            if text:
                normalized.append(text)
        return self._unique(normalized)

    def _unique(self, values):
        seen = set()
        unique_values = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            unique_values.append(value)
        return unique_values

    def _int_value(self, value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _split_once(self, value, separator):
        index = value.find(separator)
        if index == -1:
            return None
        return (value[:index], value[index + len(separator) :])

    def _crawl_sort_key(self, crawl_id):
        numbers = []
        for part in str(crawl_id).replace("-", " ").split():
            try:
                numbers.append(int(part))
            except ValueError:
                pass
        return tuple(numbers)

    def _now_iso(self):
        return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _print_latest_crawls():
    adapter = CommonCrawlAdapter.__new__(CommonCrawlAdapter)
    info = adapter.fetch_crawl_info()
    info.sort(key=lambda item: adapter._crawl_sort_key(item.get("id", "")), reverse=True)
    print("Latest Common Crawl indexes:")
    for item in info[:3]:
        print("  " + item.get("id", ""))


def _run_smoke_tests():
    try:
        from crawler.parser import ProductParser
        from crawler.storage import ProductStorage
    except ImportError:
        from parser import ProductParser
        from storage import ProductStorage

    _print_latest_crawls()

    parser = ProductParser()
    storage = ProductStorage("data/common_crawl_products")
    adapter = CommonCrawlAdapter(parser, storage)
    print("Using index: " + adapter.current_index)

    pattern = "zappos.com/product/*shoe*"
    records = adapter.search_index(pattern, max_results=5)
    print("First records for " + pattern + ":")
    for record in records[:5]:
        print(
            "  "
            + record.get("url", "")
            + " | "
            + record.get("timestamp", "")
            + " | "
            + record.get("filename", "")
        )

    if records:
        html = adapter.fetch_from_warc(records[0])
        print("First 500 chars of extracted HTML:")
        print((html or "")[:500])

    patterns = adapter.build_patterns("footwear", ["running shoes", "sneakers"])
    saved = adapter.get_products("footwear", patterns, max_pages=10)
    print(
        "Common Crawl product run: saved="
        + str(saved)
        + " extracted="
        + str(adapter.last_products_extracted)
        + " pages_fetched="
        + str(adapter.last_pages_fetched)
    )
    print(
        "Direct crawl comparison: Common Crawl reads archived, already-crawled "
        "HTML snapshots and avoids retailer robots/rate-limit failures during "
        "this run, so it should usually yield more parseable pages than a live "
        "retailer crawl over the same time budget."
    )


if __name__ == "__main__":
    _run_smoke_tests()
