"""Public shopping feed and structured-data adapter.

Retailers publish product metadata in search-result pages, price-comparison
pages, and sitemaps because they want crawlers and shopping surfaces to find
current products. This adapter uses only public HTML/XML endpoints and the
Python standard library.
"""

import datetime
import html
import html.parser
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree


if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from crawler.parser import ProductParser
from crawler.storage import ProductStorage


USER_AGENT = "Mozilla/5.0 (compatible; SemanticFieldSearchBot/1.0)"
PRODUCT_URL_MARKERS = ("/product/", "/p/", "/item/", "/dp/", "/sku/")


class ShoppingFeedAdapter:
    """Extract product records from public shopping and retailer metadata."""

    def __init__(self, parser, storage):
        self.parser = parser
        self.storage = storage
        self.last_request_at = 0.0
        self.last_google_jsonld = []
        self.last_bing_jsonld = []
        self.last_products = []
        self.request_timeout = 30

    def extract_from_google_results(self, query, max_results=50):
        """Fetch Google Shopping HTML, extract structured products, and save."""
        params = urllib.parse.urlencode({"q": query, "tbm": "shop"})
        url = "https://www.google.com/search?" + params
        html_text = self._request_text(url)
        self.last_google_jsonld = self.extract_jsonld(html_text)
        products = self._products_from_html(
            html_text,
            source="google.com",
            query=query,
            max_results=max_results,
        )
        return self._save_products(products)

    def extract_from_bing_shopping(self, query, max_results=50):
        """Fetch Bing Shopping HTML, extract structured products, and save."""
        params = urllib.parse.urlencode({"q": query})
        url = "https://www.bing.com/shop?" + params
        html_text = self._request_text(url)
        self.last_bing_jsonld = self.extract_jsonld(html_text)
        products = self._products_from_html(
            html_text,
            source="bing.com",
            query=query,
            max_results=max_results,
        )
        return self._save_products(products)

    def extract_from_price_comparison(self, url, site_name):
        """Extract offers from a public price-comparison page.

        Price-comparison pages vary widely. This method combines the most
        common structured sources: JSON-LD, JavaScript state objects, tables,
        and repeated list-like offer text.
        """
        html_text = self._request_text(url)
        products = []

        for item in self.extract_jsonld(html_text):
            products.extend(self._walk_structured_data(item, site_name, url))

        for item in self._extract_embedded_json(html_text):
            products.extend(self._find_products_in_json(item, site_name, url))

        table_parser = _OfferTableParser()
        try:
            table_parser.feed(html_text)
            table_parser.close()
        except Exception:
            pass
        products.extend(self._products_from_table_rows(table_parser.rows, site_name, url))
        products.extend(self._products_from_offer_text(html_text, site_name, url))

        return self._dedupe_products(products)

    def harvest_from_sitemap(self, domain, max_sitemaps=None):
        """Return product-looking URLs from a domain sitemap, newest first."""
        domain = domain.replace("https://", "").replace("http://", "").strip("/")
        roots = [
            "https://" + domain + "/sitemap.xml",
            "https://" + domain + "/sitemap_index.xml",
        ]
        visited = set()
        products = []

        for url in roots:
            try:
                products.extend(self._harvest_sitemap_url(url, visited, max_sitemaps))
            except RuntimeError:
                continue
            if products:
                break

        products = self._dedupe_url_lastmod(products)
        products.sort(key=lambda item: item[1] or "", reverse=True)
        return products

    def extract_jsonld(self, html_text):
        """Return valid JSON-LD objects embedded in an HTML document.

        JSON-LD is JSON formatted Linked Data. Retailers publish Product,
        Offer, AggregateRating, and ItemList objects in script tags so search
        engines and shopping crawlers can understand product names, prices,
        availability, reviews, and canonical product URLs without scraping
        visual page markup.
        """
        parsed = []
        for raw_block in self._extract_jsonld_blocks(html_text):
            cleaned = html.unescape(raw_block).strip()
            if not cleaned:
                continue
            try:
                parsed.append(json.loads(cleaned))
            except (TypeError, ValueError, json.JSONDecodeError):
                repaired = self._repair_jsonish(cleaned)
                try:
                    parsed.append(json.loads(repaired))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
        return parsed

    def _products_from_html(self, html_text, source, query, max_results):
        products = []
        for item in self.extract_jsonld(html_text):
            products.extend(self._walk_structured_data(item, source, ""))

        if len(products) < max_results:
            meta_product = self._product_from_meta(html_text, source, query)
            if meta_product:
                products.append(meta_product)

        products = self._dedupe_products(products)
        self.last_products = products[:max_results]
        return self.last_products

    def _walk_structured_data(self, data, source, fallback_url):
        products = []
        if isinstance(data, list):
            for item in data:
                products.extend(self._walk_structured_data(item, source, fallback_url))
            return products

        if not isinstance(data, dict):
            return products

        item_type = data.get("@type")
        if self._type_contains(item_type, "Product"):
            product = self._product_from_schema(data, source, fallback_url)
            if product:
                products.append(product)
        elif self._type_contains(item_type, "Offer"):
            product = self._product_from_offer(data, source, fallback_url)
            if product:
                products.append(product)
        elif self._type_contains(item_type, "ItemList"):
            for element in self._as_list(data.get("itemListElement")):
                products.extend(self._walk_structured_data(element, source, fallback_url))
        elif self._type_contains(item_type, "ListItem"):
            item = data.get("item") or data.get("url") or data
            products.extend(self._walk_structured_data(item, source, fallback_url))

        if "@graph" in data:
            products.extend(self._walk_structured_data(data["@graph"], source, fallback_url))

        for value in data.values():
            if isinstance(value, (dict, list)):
                products.extend(self._walk_structured_data(value, source, fallback_url))

        return products

    def _product_from_schema(self, schema, source, fallback_url):
        name = self._first_text(schema.get("name"))
        if not name:
            return None

        offer = self._first_dict(schema.get("offers"))
        aggregate = self._first_dict(schema.get("aggregateRating"))
        price = None
        url = self._first_text(schema.get("url")) or fallback_url
        in_stock = True

        if offer:
            price = self._price_value(offer.get("price") or offer.get("lowPrice"))
            url = self._first_text(offer.get("url")) or url
            availability = self._first_text(offer.get("availability"))
            if "OutOfStock" in availability or "Discontinued" in availability:
                in_stock = False

        rating = self._float_or_none(aggregate.get("ratingValue")) if aggregate else None
        review_count = None
        if aggregate:
            review_count = self._int_or_none(
                aggregate.get("reviewCount") or aggregate.get("ratingCount")
            )

        image_url = self._image_url(schema.get("image"))
        description = self._first_text(schema.get("description"))
        return self._product_record(
            name=name,
            price=price,
            url=url,
            image_url=image_url,
            rating=rating,
            review_count=review_count,
            in_stock=in_stock,
            source=source,
            text=name + " " + description,
        )

    def _product_from_offer(self, offer, source, fallback_url):
        name = self._first_text(offer.get("name") or offer.get("description"))
        item = offer.get("itemOffered")
        if isinstance(item, dict):
            name = self._first_text(item.get("name")) or name
        if not name:
            return None
        return self._product_record(
            name=name,
            price=self._price_value(offer.get("price") or offer.get("lowPrice")),
            url=self._first_text(offer.get("url")) or fallback_url,
            image_url=self._image_url(item.get("image")) if isinstance(item, dict) else None,
            rating=None,
            review_count=None,
            in_stock="OutOfStock" not in self._first_text(offer.get("availability")),
            source=source,
            text=name,
        )

    def _product_from_meta(self, html_text, source, query):
        parser = _MetaParser()
        try:
            parser.feed(html_text)
            parser.close()
        except Exception:
            pass

        name = (
            parser.values.get("product:title")
            or parser.values.get("og:title")
            or parser.values.get("twitter:title")
        )
        price = parser.values.get("product:price:amount") or parser.values.get("og:price:amount")
        url = parser.values.get("og:url") or parser.values.get("twitter:url")
        image_url = parser.values.get("og:image") or parser.values.get("twitter:image")

        if not name or name.strip().lower() == query.strip().lower():
            return None

        return self._product_record(
            name=name,
            price=self._price_value(price),
            url=url or "",
            image_url=image_url,
            rating=None,
            review_count=None,
            in_stock=True,
            source=source,
            text=name,
        )

    def _extract_jsonld_blocks(self, html_text):
        parser = _JsonLdBlockParser()
        try:
            parser.feed(html_text)
            parser.close()
        except Exception:
            pass
        return parser.blocks

    def _extract_embedded_json(self, html_text):
        pattern = re.compile(
            r'(?:var\s+\w+|window\.__\w+__)\s*=\s*(\{.*?\});',
            re.DOTALL,
        )
        items = []
        for match in pattern.finditer(html_text):
            raw = html.unescape(match.group(1)).strip()
            try:
                items.append(json.loads(raw))
            except (TypeError, ValueError, json.JSONDecodeError):
                try:
                    items.append(json.loads(self._repair_jsonish(raw)))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
        return items

    def _find_products_in_json(self, data, source, fallback_url, depth=0):
        if depth > 12:
            return []
        products = []
        if isinstance(data, dict):
            if self._json_looks_like_product(data):
                product = self._generic_json_product(data, source, fallback_url)
                if product:
                    products.append(product)
            for value in data.values():
                if isinstance(value, (dict, list)):
                    products.extend(
                        self._find_products_in_json(value, source, fallback_url, depth + 1)
                    )
        elif isinstance(data, list):
            for item in data:
                products.extend(self._find_products_in_json(item, source, fallback_url, depth + 1))
        return products

    def _json_looks_like_product(self, data):
        keys = set(data.keys())
        name_keys = {"name", "title", "productName", "product_title", "description"}
        price_keys = {"price", "salePrice", "currentPrice", "lowPrice", "amount"}
        retailer_keys = {"retailer", "seller", "merchant", "store"}
        return bool(keys & name_keys) and (bool(keys & price_keys) or bool(keys & retailer_keys))

    def _generic_json_product(self, data, source, fallback_url):
        name = self._first_text(
            data.get("name")
            or data.get("title")
            or data.get("productName")
            or data.get("product_title")
        )
        if not name:
            return None
        source_name = self._first_text(
            data.get("retailer") or data.get("seller") or data.get("merchant")
        ) or source
        return self._product_record(
            name=name,
            price=self._price_value(
                data.get("price")
                or data.get("salePrice")
                or data.get("currentPrice")
                or data.get("lowPrice")
                or data.get("amount")
            ),
            url=self._first_text(data.get("url") or data.get("productUrl")) or fallback_url,
            image_url=self._image_url(data.get("image") or data.get("imageUrl")),
            rating=self._float_or_none(data.get("rating") or data.get("averageRating")),
            review_count=self._int_or_none(data.get("reviewCount") or data.get("numReviews")),
            in_stock=True,
            source=source_name,
            text=name + " " + self._first_text(data.get("description")),
        )

    def _products_from_table_rows(self, rows, source, fallback_url):
        products = []
        for row in rows:
            cells = [cell.strip() for cell in row if cell.strip()]
            if len(cells) < 2:
                continue
            joined = " | ".join(cells)
            price = self._price_value(joined)
            if price is None:
                continue
            name = cells[0]
            retailer = cells[2] if len(cells) > 2 else source
            products.append(
                self._product_record(
                    name=name,
                    price=price,
                    url=fallback_url,
                    image_url=None,
                    rating=None,
                    review_count=None,
                    in_stock=True,
                    source=retailer,
                    text=joined,
                )
            )
        return products

    def _products_from_offer_text(self, html_text, source, fallback_url):
        text = re.sub(r"<script\b.*?</script>", " ", html_text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style\b.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", "\n", text)
        lines = [html.unescape(line).strip() for line in text.splitlines()]
        products = []

        for line in lines:
            if len(line) < 8 or "$" not in line:
                continue
            price = self._price_value(line)
            if price is None:
                continue
            name = re.sub(r"\$?\d[\d,]*(?:\.\d{2})?", "", line).strip(" -|:")
            if len(name) < 4:
                continue
            products.append(
                self._product_record(
                    name=name[:160],
                    price=price,
                    url=fallback_url,
                    image_url=None,
                    rating=None,
                    review_count=None,
                    in_stock=True,
                    source=source,
                    text=line,
                )
            )
        return products

    def _harvest_sitemap_url(self, sitemap_url, visited, max_sitemaps=None):
        if sitemap_url in visited:
            return []
        if max_sitemaps is not None and len(visited) >= int(max_sitemaps):
            return []
        visited.add(sitemap_url)

        xml_text = self._request_text(sitemap_url)
        try:
            root = ElementTree.fromstring(xml_text)
        except ElementTree.ParseError as error:
            raise RuntimeError("Invalid sitemap XML: " + str(error))

        tag = self._local_name(root.tag)
        products = []
        if tag == "sitemapindex":
            for sitemap in root:
                if self._local_name(sitemap.tag) != "sitemap":
                    continue
                loc = self._child_text(sitemap, "loc")
                if not loc:
                    continue
                try:
                    products.extend(self._harvest_sitemap_url(loc, visited, max_sitemaps))
                except RuntimeError:
                    continue
            return products

        for url_node in root:
            if self._local_name(url_node.tag) != "url":
                continue
            loc = self._child_text(url_node, "loc")
            if not loc or not self._looks_like_product_url(loc):
                continue
            lastmod = self._child_text(url_node, "lastmod")
            products.append((loc, lastmod))
        return products

    def _request_text(self, url):
        elapsed = time.time() - self.last_request_at
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)

        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                raw = response.read()
                charset = response.headers.get_content_charset() or "utf-8"
                self.last_request_at = time.time()
                return raw.decode(charset, errors="replace")
        except urllib.error.HTTPError as error:
            self.last_request_at = time.time()
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                "Request failed with HTTP " + str(error.code) + ": " + body[:300]
            )
        except urllib.error.URLError as error:
            self.last_request_at = time.time()
            raise RuntimeError("Request failed: " + str(error.reason))

    def _save_products(self, products):
        saved_count = 0
        for product in products:
            if self.storage.save(product):
                saved_count += 1
        return saved_count

    def _product_record(
        self,
        name,
        price,
        url,
        image_url,
        rating,
        review_count,
        in_stock,
        source,
        text,
    ):
        return {
            "name": str(name or ""),
            "price": price,
            "url": str(url or ""),
            "image_url": image_url,
            "rating": rating,
            "review_count": review_count,
            "in_stock": in_stock,
            "source": str(source or ""),
            "category": self._category_from_text(text),
            "attributes": self.parser.extract_attributes(text),
            "scraped_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "data_freshness": "fresh",
        }

    def _category_from_text(self, text):
        lowered = (text or "").lower()
        if any(word in lowered for word in ("shoe", "sneaker", "boot", "running")):
            return "footwear"
        if any(word in lowered for word in ("laptop", "headphone", "charger", "phone")):
            return "electronics"
        if any(word in lowered for word in ("jacket", "shirt", "pants")):
            return "clothing"
        if any(word in lowered for word in ("hiking", "camping", "trail")):
            return "outdoor_gear"
        return "other"

    def _price_value(self, value):
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        return self.parser.extract_price(str(value))

    def _first_dict(self, value):
        if isinstance(value, dict):
            return value
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    return item
        return {}

    def _as_list(self, value):
        if isinstance(value, list):
            return value
        if value is None:
            return []
        return [value]

    def _first_text(self, value):
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, list):
            for item in value:
                text = self._first_text(item)
                if text:
                    return text
            return ""
        if isinstance(value, dict):
            return self._first_text(value.get("url") or value.get("@id") or value.get("name"))
        return str(value)

    def _image_url(self, value):
        text = self._first_text(value)
        return text or None

    def _type_contains(self, value, wanted):
        if isinstance(value, list):
            return any(self._type_contains(item, wanted) for item in value)
        text = str(value or "")
        return wanted.lower() in text.lower()

    def _repair_jsonish(self, raw):
        repaired = re.sub(r",\s*([}\]])", r"\1", raw)
        return repaired

    def _looks_like_product_url(self, url):
        lowered = url.lower()
        return any(marker in lowered for marker in PRODUCT_URL_MARKERS)

    def _local_name(self, tag):
        return tag.rsplit("}", 1)[-1]

    def _child_text(self, node, child_name):
        for child in node:
            if self._local_name(child.tag) == child_name:
                return (child.text or "").strip()
        return ""

    def _dedupe_url_lastmod(self, items):
        by_url = {}
        for url, lastmod in items:
            if url not in by_url or (lastmod or "") > (by_url[url] or ""):
                by_url[url] = lastmod
        return [(url, lastmod) for url, lastmod in by_url.items()]

    def _dedupe_products(self, products):
        deduped = []
        seen = set()
        for product in products:
            name = (product.get("name") or "").strip().lower()
            url = (product.get("url") or "").strip().lower()
            key = (name, url)
            if not name or key in seen:
                continue
            seen.add(key)
            deduped.append(product)
        return deduped

    def _float_or_none(self, value):
        try:
            return float(str(value).replace(",", ""))
        except (TypeError, ValueError):
            return None

    def _int_or_none(self, value):
        try:
            return int(str(value).replace(",", ""))
        except (TypeError, ValueError):
            return None


class _JsonLdBlockParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.blocks = []
        self._in_jsonld = False
        self._current = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "script":
            return
        attrs_dict = {name.lower(): value for name, value in attrs}
        script_type = (attrs_dict.get("type") or "").lower()
        if script_type == "application/ld+json":
            self._in_jsonld = True
            self._current = []

    def handle_endtag(self, tag):
        if tag.lower() == "script" and self._in_jsonld:
            self.blocks.append("".join(self._current))
            self._in_jsonld = False
            self._current = []

    def handle_data(self, data):
        if self._in_jsonld:
            self._current.append(data)

    def handle_entityref(self, name):
        if self._in_jsonld:
            self._current.append("&" + name + ";")

    def handle_charref(self, name):
        if self._in_jsonld:
            self._current.append("&#" + name + ";")


class _MetaParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.values = {}

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "meta":
            return
        attrs_dict = {name.lower(): value for name, value in attrs}
        key = attrs_dict.get("property") or attrs_dict.get("name")
        content = attrs_dict.get("content")
        if key and content:
            self.values[key] = content


class _OfferTableParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self._in_row = False
        self._in_cell = False
        self._current_row = []
        self._current_cell = []

    def handle_starttag(self, tag, attrs):
        del attrs
        tag = tag.lower()
        if tag == "tr":
            self._in_row = True
            self._current_row = []
        elif self._in_row and tag in ("td", "th"):
            self._in_cell = True
            self._current_cell = []

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self._in_cell:
            self._current_row.append(" ".join(self._current_cell).strip())
            self._in_cell = False
            self._current_cell = []
        elif tag == "tr" and self._in_row:
            if self._current_row:
                self.rows.append(self._current_row)
            self._in_row = False
            self._current_row = []

    def handle_data(self, data):
        if self._in_cell:
            text = data.strip()
            if text:
                self._current_cell.append(text)


def _print_jsonld_blocks(adapter, html_text):
    blocks = adapter._extract_jsonld_blocks(html_text)
    print("JSON-LD block count=" + str(len(blocks)), flush=True)
    for index, block in enumerate(blocks, 1):
        print("JSON-LD block " + str(index) + ":", flush=True)
        print(block.strip(), flush=True)


def _print_products(products):
    print("products extracted=" + str(len(products)), flush=True)
    for product in products:
        print(json.dumps(product, indent=2, sort_keys=True), flush=True)


def _run_live_tests():
    storage = ProductStorage("/tmp/shopping_feed_test_products")
    adapter = ShoppingFeedAdapter(ProductParser(), storage)
    adapter.request_timeout = 8

    query = "running shoes under $80"

    google_url = "https://www.google.com/search?" + urllib.parse.urlencode(
        {"q": query, "tbm": "shop"}
    )
    google_html = adapter._request_text(google_url)
    print("Google Shopping " + repr(query), flush=True)
    _print_jsonld_blocks(adapter, google_html)
    google_products = adapter._products_from_html(google_html, "google.com", query, 50)
    google_saved = adapter._save_products(google_products)
    print("Google saved=" + str(google_saved), flush=True)
    _print_products(adapter.last_products)

    print("Bing Shopping " + repr(query), flush=True)
    bing_saved = adapter.extract_from_bing_shopping(query)
    print("Bing saved=" + str(bing_saved), flush=True)
    _print_products(adapter.last_products)
    print("Compare retailer/source coverage by checking product source/url fields above.", flush=True)

    picked_url = None
    for domain in ("www.bestbuy.com", "www.zappos.com"):
        print("Sitemap harvest " + domain, flush=True)
        product_urls = adapter.harvest_from_sitemap(domain, max_sitemaps=4)
        print("product URL count=" + str(len(product_urls)), flush=True)
        for url, lastmod in product_urls[:5]:
            print((lastmod or "(no lastmod)") + " " + url, flush=True)
        if product_urls and not picked_url:
            picked_url = product_urls[0][0]

    if picked_url:
        print("Fetching sitemap product URL: " + picked_url, flush=True)
        product_html = adapter._request_text(picked_url)
        structured = adapter.extract_jsonld(product_html)
        print(json.dumps(structured, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    _run_live_tests()
