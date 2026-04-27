import datetime
import html.parser
import json
import re
import sys
import urllib.parse


class ProductParser(html.parser.HTMLParser):
    """Extract product-like records from listing HTML using only HTMLParser.

    Extraction priority for each page:
    1. JSON-LD <script> blocks  — most reliable, structured, SEO-required
    2. __NEXT_DATA__ script      — Next.js SSR pages (Zappos, many modern retailers)
    3. HTML element parsing      — fallback for server-rendered traditional sites

    All three are combined and deduplicated by normalised name.
    """

    ATTRIBUTE_VOCABULARY = {
        "leather",
        "mesh",
        "synthetic",
        "rubber",
        "foam",
        "waterproof",
        "breathable",
        "cushioned",
        "lightweight",
        "running",
        "hiking",
        "trail",
        "road",
        "gym",
        "wide",
        "narrow",
        "neutral",
        "stability",
        "motion control",
    }

    PRODUCT_MARKERS = (
        "product",
        "product-card",
        "product_item",
        "product-item",
        "item-card",
        "listing-item",
        "catalog-item",
        "sku",
        # Zappos / modern retail class fragments
        "search-result",
        "searchresult",
        "sr__item",
        "sr-grid",
        "productCard",
        "productgrid",
        "product-grid",
        "result-item",
        "grid-item",
        "gridItem",
        "product-list-item",
        "productlistitem",
        "ar-searchresult",
        "ar-product",
        "tile",
        "product-tile",
        "productTile",
    )
    NAME_MARKERS = ("name", "title", "product-name", "product-title")
    PRICE_MARKERS = ("price", "amount", "sale", "cost")
    RATING_MARKERS = ("rating", "stars", "score")
    REVIEW_MARKERS = ("review", "reviews")
    EXCLUDED_LINK_PARTS = ("login", "cart", "checkout", "account", "wishlist")
    PRODUCT_LINK_PARTS = ("/product", "/item", "/p/", "/dp/")
    CATEGORY_LINK_WORDS = ("shoes", "boots", "laptop", "running", "hiking", "sneaker")
    PAGINATION_PATTERNS = ("?page=", "?p=", "/page/", "?start=", "?offset=", "&page=", "&p=")
    VOID_TAGS = (
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    )

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.products = []
        self.source_url = ""
        self.source_domain = ""
        self.scraped_at = ""
        self.base_url = ""
        self.stack = []
        self.current_product = None
        self._container_count = 0

    def parse(self, html, source_url):
        """Parse raw HTML from source_url into product dictionaries.

        Tries JSON-LD, __NEXT_DATA__, then HTML element parsing.
        Returns deduplicated union of all three.
        """
        self.source_url = source_url
        self.base_url = source_url
        self.source_domain = urllib.parse.urlparse(source_url).netloc.lower()
        self.scraped_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

        all_products = []
        seen_names = set()

        def _merge(product_list, label):
            added = 0
            for product in product_list:
                name_key = (product.get("name") or "").lower().strip()
                if name_key and name_key not in seen_names:
                    seen_names.add(name_key)
                    all_products.append(product)
                    added += 1
            if added:
                print(
                    label + " extracted " + str(added) + " products from " + source_url,
                    file=sys.stderr,
                )
            return added

        _merge(self._extract_json_ld_products(html), "JSON-LD")
        _merge(self._extract_next_data_products(html), "NEXT_DATA")

        # HTML element parsing
        self.reset()
        self.products = []
        self.stack = []
        self.current_product = None
        self._container_count = 0
        self.feed(html)
        self.close()
        if self.current_product is not None:
            self._finish_product()

        html_added = _merge(list(self.products), "HTML")

        # Yield report
        short_url = source_url if len(source_url) <= 70 else source_url[:67] + "..."
        print(
            "YIELD Page: "
            + short_url
            + " | Containers found: "
            + str(self._container_count)
            + " | Products extracted: "
            + str(len(all_products)),
            file=sys.stderr,
        )

        if self._container_count > 0 and html_added == 0 and len(all_products) == 0:
            first_html = self._get_first_container_html(html)
            if first_html:
                print(
                    "First container HTML (500 chars): " + first_html[:500],
                    file=sys.stderr,
                )

        return all_products

    # ------------------------------------------------------------------
    # JSON-LD extraction
    # ------------------------------------------------------------------

    def _extract_json_ld_products(self, html):
        products = []
        pattern = re.compile(
            r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
            re.DOTALL | re.IGNORECASE,
        )
        for match in pattern.finditer(html):
            try:
                data = json.loads(match.group(1))
            except (json.JSONDecodeError, ValueError):
                continue
            products.extend(self._walk_json_ld(data))
        return products

    def _walk_json_ld(self, data):
        products = []
        if isinstance(data, list):
            for item in data:
                products.extend(self._walk_json_ld(item))
        elif isinstance(data, dict):
            item_type = data.get("@type", "")
            if isinstance(item_type, list):
                item_type = " ".join(item_type)

            if "Product" in item_type:
                product = self._json_ld_to_product(data)
                if product:
                    products.append(product)
            elif item_type in ("ItemList", "OfferCatalog"):
                for element in data.get("itemListElement", []):
                    item = element.get("item", element) if isinstance(element, dict) else element
                    products.extend(self._walk_json_ld(item))
            else:
                if "@graph" in data:
                    products.extend(self._walk_json_ld(data["@graph"]))
                for value in data.values():
                    if isinstance(value, (dict, list)):
                        products.extend(self._walk_json_ld(value))
        return products

    def _json_ld_to_product(self, item):
        name = item.get("name", "")
        if not name:
            return None

        price = None
        url = item.get("url", self.source_url)
        image_url = None
        rating = None
        review_count = None
        in_stock = True

        offers = item.get("offers", {})
        if isinstance(offers, list):
            offers = offers[0] if offers else {}
        if isinstance(offers, dict):
            price_str = str(offers.get("price", ""))
            price = self.extract_price(price_str)
            availability = offers.get("availability", "")
            if "OutOfStock" in availability or "Discontinued" in availability:
                in_stock = False

        image = item.get("image", "")
        if isinstance(image, list):
            image = image[0] if image else ""
        if isinstance(image, dict):
            image = image.get("url", "")
        image_url = str(image) if image else None

        agg_rating = item.get("aggregateRating", {})
        if isinstance(agg_rating, dict):
            rv = agg_rating.get("ratingValue")
            if rv is not None:
                try:
                    rating = float(rv)
                except (ValueError, TypeError):
                    pass
            rc = agg_rating.get("reviewCount") or agg_rating.get("ratingCount")
            if rc is not None:
                try:
                    review_count = int(str(rc).replace(",", ""))
                except (ValueError, TypeError):
                    pass

        description = str(item.get("description", ""))
        attributes = self.extract_attributes(str(name) + " " + description)

        return {
            "name": str(name),
            "price": price,
            "url": str(url),
            "image_url": image_url,
            "attributes": attributes,
            "rating": rating,
            "review_count": review_count,
            "in_stock": in_stock,
            "source": self.source_domain,
            "scraped_at": self.scraped_at,
        }

    # ------------------------------------------------------------------
    # __NEXT_DATA__ extraction (Next.js SSR — Zappos, etc.)
    # ------------------------------------------------------------------

    def _extract_next_data_products(self, html):
        pattern = re.compile(
            r'<script[^>]+id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>',
            re.DOTALL | re.IGNORECASE,
        )
        match = pattern.search(html)
        if not match:
            return []
        try:
            data = json.loads(match.group(1))
        except (json.JSONDecodeError, ValueError):
            return []
        return self._find_products_in_json(data)

    def _find_products_in_json(self, data, depth=0):
        if depth > 10:
            return []
        products = []
        if isinstance(data, dict):
            if self._json_looks_like_product(data):
                product = self._generic_json_to_product(data)
                if product:
                    products.append(product)
            else:
                for value in data.values():
                    if isinstance(value, (dict, list)):
                        products.extend(self._find_products_in_json(value, depth + 1))
        elif isinstance(data, list):
            for item in data:
                products.extend(self._find_products_in_json(item, depth + 1))
        return products

    def _json_looks_like_product(self, data):
        name_keys = {"productName", "name", "displayName", "title", "productTitle"}
        price_keys = {
            "currentPrice", "salePrice", "price", "originalPrice", "regularPrice",
            "msrp", "listPrice",
        }
        id_keys = {"productId", "styleId", "sku", "itemId", "productSku", "upc"}

        has_name = bool(name_keys & set(data.keys()))
        has_price = bool(price_keys & set(data.keys()))
        has_id = bool(id_keys & set(data.keys()))
        return has_name and (has_price or has_id)

    def _generic_json_to_product(self, data):
        name = (
            data.get("productName")
            or data.get("name")
            or data.get("displayName")
            or data.get("title")
            or data.get("productTitle")
            or ""
        )
        if not name:
            return None

        price_raw = (
            data.get("currentPrice")
            or data.get("salePrice")
            or data.get("price")
            or data.get("originalPrice")
            or data.get("regularPrice")
            or ""
        )
        price = self.extract_price(str(price_raw)) if price_raw else None

        url = data.get("productUrl") or data.get("url") or data.get("href") or self.source_url
        if url and not str(url).startswith("http"):
            url = urllib.parse.urljoin(self.source_url, str(url))

        image_url = (
            data.get("thumbnailImageUrl")
            or data.get("imageUrl")
            or data.get("image")
            or data.get("img")
        )
        if isinstance(image_url, dict):
            image_url = image_url.get("url", "")

        rating = None
        rating_raw = data.get("avgRating") or data.get("rating") or data.get("averageRating")
        if rating_raw:
            try:
                rating = float(rating_raw)
            except (ValueError, TypeError):
                pass

        review_count = None
        review_raw = data.get("numReviews") or data.get("reviewCount") or data.get("totalReviews")
        if review_raw:
            try:
                review_count = int(str(review_raw).replace(",", ""))
            except (ValueError, TypeError):
                pass

        description = str(data.get("description") or data.get("shortDescription") or "")
        attributes = self.extract_attributes(str(name) + " " + description)

        return {
            "name": str(name),
            "price": price,
            "url": str(url),
            "image_url": str(image_url) if image_url else None,
            "attributes": attributes,
            "rating": rating,
            "review_count": review_count,
            "in_stock": True,
            "source": self.source_domain,
            "scraped_at": self.scraped_at,
        }

    # ------------------------------------------------------------------
    # HTML element parsing (HTMLParser callbacks)
    # ------------------------------------------------------------------

    def handle_starttag(self, tag, attrs):
        attrs_dict = self._attrs_to_dict(attrs)
        node = {
            "tag": tag,
            "attrs": attrs_dict,
            "text": [],
        }
        self.stack.append(node)

        if self.current_product is not None and tag not in self.VOID_TAGS:
            self.current_product["depth"] += 1

        if self.current_product is None and self._is_product_container(tag, attrs_dict):
            self._container_count += 1
            self.current_product = self._new_product()
            self.current_product["depth"] = 1

        if self.current_product is None:
            return

        self._collect_attribute_text(attrs_dict)

        if tag == "a":
            href = attrs_dict.get("href")
            if href:
                self.current_product["links"].append(urllib.parse.urljoin(self.base_url, href))

        if tag == "img":
            image_url = (
                attrs_dict.get("src")
                or attrs_dict.get("data-src")
                or attrs_dict.get("data-original")
            )
            if image_url:
                self.current_product["images"].append(
                    urllib.parse.urljoin(self.base_url, image_url)
                )

            alt = attrs_dict.get("alt")
            if alt:
                self.current_product["name_candidates"].append(alt)
                self.current_product["all_text"].append(alt)

            self._pop_node(tag)

    def handle_endtag(self, tag):
        node = self._pop_node(tag)
        node_text = ""
        if node is not None:
            node_text = self._clean_text(" ".join(node["text"]))

        if self.current_product is None:
            return

        if node is not None:
            attrs = node["attrs"]
            marker_text = self._marker_text(attrs)

            if node_text:
                if tag in ("h1", "h2", "h3", "h4") or self._contains_any(
                    marker_text, self.NAME_MARKERS
                ):
                    self.current_product["name_candidates"].append(node_text)

                if self._contains_any(marker_text, self.PRICE_MARKERS):
                    self.current_product["price_candidates"].append(node_text)

                if self._contains_any(marker_text, self.RATING_MARKERS):
                    self.current_product["rating_candidates"].append(node_text)

                if self._contains_any(marker_text, self.REVIEW_MARKERS):
                    self.current_product["review_candidates"].append(node_text)

                if tag == "a":
                    self.current_product["link_texts"].append(node_text)

        self.current_product["depth"] -= 1
        if self.current_product["depth"] <= 0:
            self._finish_product()

    def handle_data(self, data):
        text = data.strip()
        if not text:
            return

        if self.stack:
            self.stack[-1]["text"].append(text)

        if self.current_product is not None:
            self.current_product["all_text"].append(text)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def extract_price(self, text):
        """Return the first price-like value in text, or None."""
        if not text:
            return None

        pattern = re.compile(
            r"(?:USD\s*)?\$?\s*([0-9]+[,.][0-9]{2}|[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?|[0-9]+)",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            raw = match.group(1)
            value = self._normalize_price(raw)
            if value is not None:
                return value
        return None

    def extract_attributes(self, text):
        """Extract only known product attributes from text."""
        if not text:
            return []

        lowered = text.lower()
        found = []
        for attribute in sorted(self.ATTRIBUTE_VOCABULARY):
            pattern = r"\b" + re.escape(attribute) + r"\b"
            if re.search(pattern, lowered):
                found.append(attribute)
        return found

    def detect_stock(self, html_section):
        """Return False for explicit unavailable text, True otherwise."""
        if not html_section:
            return True

        lowered = html_section.lower()
        out_patterns = (
            "out of stock",
            "sold out",
            "unavailable",
            "notify me",
            "coming soon",
        )
        in_patterns = ("in stock", "add to cart", "buy now", "available")

        if any(pattern in lowered for pattern in out_patterns):
            return False
        if any(pattern in lowered for pattern in in_patterns):
            return True
        return True

    def extract_links(self, html, base_url):
        """Extract deduplicated product/category links from anchor hrefs."""
        parser = _LinkParser(base_url, self)
        parser.feed(html)
        parser.close()
        return parser.links

    def extract_pagination_links(self, html, base_url):
        """Extract pagination links (same-level, not deeper)."""
        links = []
        seen = set()
        for match in re.finditer(r'href=["\']([^"\'#][^"\']*)["\']', html, re.IGNORECASE):
            href = match.group(1).strip()
            if not href or href.startswith("javascript"):
                continue
            absolute = urllib.parse.urljoin(base_url, href)
            if not any(pat in absolute for pat in self.PAGINATION_PATTERNS):
                continue
            parsed = urllib.parse.urlparse(absolute)
            if parsed.scheme not in ("http", "https"):
                continue
            normalized = urllib.parse.urlunparse(parsed._replace(fragment=""))
            if normalized not in seen:
                seen.add(normalized)
                links.append(normalized)
        return links

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _new_product(self):
        return {
            "depth": 0,
            "all_text": [],
            "links": [],
            "link_texts": [],
            "images": [],
            "name_candidates": [],
            "price_candidates": [],
            "rating_candidates": [],
            "review_candidates": [],
        }

    def _finish_product(self):
        section = self.current_product
        all_text = self._clean_text(" ".join(section["all_text"]))
        name = self._choose_name(section)
        price = self._choose_price(section, all_text)

        if name and (price is not None or section["links"] or section["images"]):
            product = {
                "name": name,
                "price": price,
                "url": self._choose_url(section),
                "image_url": section["images"][0] if section["images"] else None,
                "attributes": self.extract_attributes(all_text),
                "rating": self._extract_rating(section, all_text),
                "review_count": self._extract_review_count(section, all_text),
                "in_stock": self.detect_stock(all_text),
                "source": self.source_domain,
                "scraped_at": self.scraped_at,
            }
            self.products.append(product)

        self.current_product = None

    def _choose_name(self, section):
        candidates = section["name_candidates"] + section["link_texts"]
        for candidate in candidates:
            cleaned = self._clean_text(candidate)
            if cleaned and not self._is_excluded_label(cleaned) and not self._looks_price_only(cleaned):
                return cleaned
        return ""

    def _choose_price(self, section, all_text):
        for candidate in section["price_candidates"]:
            price = self.extract_price(candidate)
            if price is not None:
                return price
        return self.extract_price(all_text)

    def _choose_url(self, section):
        for url in section["links"]:
            if self._link_looks_followable(url):
                return url
        if section["links"]:
            return section["links"][0]
        return self.source_url

    def _extract_rating(self, section, all_text):
        candidates = " ".join(section["rating_candidates"] + [all_text])
        patterns = (
            r"([0-5](?:\.[0-9])?)\s*(?:out of|/)\s*5",
            r"rating[:\s]+([0-5](?:\.[0-9])?)",
            r"([0-5](?:\.[0-9])?)\s*stars?",
        )
        for pattern in patterns:
            match = re.search(pattern, candidates, flags=re.IGNORECASE)
            if match:
                return float(match.group(1))
        return None

    def _extract_review_count(self, section, all_text):
        candidates = " ".join(section["review_candidates"] + [all_text])
        patterns = (
            r"([0-9][0-9,]*)\s+reviews?",
            r"reviews?[:\s]+([0-9][0-9,]*)",
        )
        for pattern in patterns:
            match = re.search(pattern, candidates, flags=re.IGNORECASE)
            if match:
                return int(match.group(1).replace(",", ""))
        return None

    def _collect_attribute_text(self, attrs):
        for key in ("alt", "title", "aria-label"):
            value = attrs.get(key)
            if value:
                self.current_product["all_text"].append(value)

    def _is_product_container(self, tag, attrs):
        if tag not in ("article", "div", "li", "section"):
            return False

        marker_text = self._marker_text(attrs)
        if self._contains_any(marker_text, self.PRODUCT_MARKERS):
            return True

        itemtype = attrs.get("itemtype", "").lower()
        if "schema.org/product" in itemtype:
            return True

        # Data attributes used by Zappos and other modern retailers
        for attr_name in ("data-product-id", "data-productid", "data-item-id", "data-sku", "data-style-id"):
            if attrs.get(attr_name):
                return True

        return False

    def _link_looks_followable(self, url):
        parsed = urllib.parse.urlparse(url)
        path = parsed.path.lower()

        if any(excluded in path for excluded in self.EXCLUDED_LINK_PARTS):
            return False

        if any(part in path for part in self.PRODUCT_LINK_PARTS):
            return True

        return any(word in path for word in self.CATEGORY_LINK_WORDS)

    def _attrs_to_dict(self, attrs):
        result = {}
        for key, value in attrs:
            result[key.lower()] = value or ""
        return result

    def _marker_text(self, attrs):
        parts = []
        for key in (
            "class", "id", "itemprop", "itemtype", "aria-label",
            "title", "data-testid", "data-automation", "data-cy",
        ):
            value = attrs.get(key)
            if value:
                parts.append(value)
        return " ".join(parts).lower()

    def _contains_any(self, text, markers):
        return any(marker in text for marker in markers)

    def _pop_node(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index]["tag"] == tag:
                node = self.stack.pop(index)
                if self.stack and index == len(self.stack):
                    self.stack[-1]["text"].append(" ".join(node["text"]))
                return node
        return None

    def _clean_text(self, text):
        return re.sub(r"\s+", " ", text or "").strip()

    def _is_excluded_label(self, text):
        lowered = text.lower()
        return any(excluded == lowered for excluded in self.EXCLUDED_LINK_PARTS)

    def _looks_price_only(self, text):
        compact = re.sub(r"[\s$,.]", "", text)
        if not compact:
            return False
        compact_without_currency = compact.replace("USD", "").replace("usd", "")
        if re.search(r"[a-zA-Z]", compact_without_currency):
            return False
        return self.extract_price(text) is not None

    def _normalize_price(self, raw):
        raw = raw.strip()
        if "," in raw and "." in raw:
            raw = raw.replace(",", "")
        elif "," in raw:
            raw = raw.replace(",", ".")

        try:
            return float(raw)
        except ValueError:
            return None

    def _get_first_container_html(self, html):
        """Return the HTML of the first recognised product container (up to 500 chars)."""
        for tag in ("article", "div", "li", "section"):
            for marker in self.PRODUCT_MARKERS[:10]:
                pattern = re.compile(
                    r"<"
                    + tag
                    + r"[^>]*(?:class|id|data-testid)=['\"][^'\"]*"
                    + re.escape(marker)
                    + r"[^'\"]*['\"][^>]*>",
                    re.IGNORECASE,
                )
                match = pattern.search(html)
                if match:
                    return html[match.start() : match.start() + 500]
        return ""


class ZapposParser(ProductParser):
    """Zappos-specific parser.

    Zappos is a Next.js SSR site. Product data lives in:
    1. <script id="__NEXT_DATA__"> — full product catalog for the page
    2. <script type="application/ld+json"> — schema.org Product records

    HTML element parsing is the last fallback because Zappos uses
    hashed CSS-module class names that are unpredictable.
    Known stable data attributes: data-product-id, data-style-id.
    """

    def parse_zappos(self, html, source_url):
        """Parse a Zappos category/search/listing page."""
        return self.parse(html, source_url)


class _LinkParser(html.parser.HTMLParser):
    def __init__(self, base_url, product_parser):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.product_parser = product_parser
        self.links = []
        self.seen = set()

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return

        attrs_dict = {}
        for key, value in attrs:
            attrs_dict[key.lower()] = value or ""

        href = attrs_dict.get("href")
        if not href:
            return

        absolute_url = urllib.parse.urljoin(self.base_url, href)
        if not self.product_parser._link_looks_followable(absolute_url):
            return

        if absolute_url not in self.seen:
            self.seen.add(absolute_url)
            self.links.append(absolute_url)


def _sample_html_pages():
    return [
        """
        <html><body>
          <article class="product-card">
            <a href="/product/road-runner"><img src="/img/road.jpg" alt="Road Runner Mesh Shoe"></a>
            <h2 class="product-title">Road Runner Mesh Shoe</h2>
            <p class="price">$79.99</p>
            <p>Lightweight breathable mesh running road shoe with foam cushioning.</p>
            <span class="rating">4.5 out of 5</span><span>128 reviews</span>
            <button>Add to cart</button>
          </article>
          <article class="product-card">
            <a href="/product/trail-guard"><img data-src="/img/trail.jpg" alt="Trail Guard Hiking Boot"></a>
            <h2 class="product-title">Trail Guard Hiking Boot</h2>
            <p class="price">USD 129.00</p>
            <p>Waterproof leather hiking boot with rubber outsole for trail stability.</p>
            <span class="rating">Rating: 4.2</span><span>62 reviews</span>
            <button>Buy now</button>
          </article>
          <article class="product-card">
            <a href="/cart">Cart</a>
            <a href="/item/gym-flex">Gym Flex Trainer</a>
            <p class="price">From $69</p>
            <p>Synthetic lightweight gym trainer, neutral fit, cushioned foam sole.</p>
            <span>Sold out</span>
          </article>
        </body></html>
        """,
        """
        <ul class="grid">
          <li class="catalog-item">
            <a href="https://shop.example.com/p/wide-runner"><h3>Wide Runner 2</h3></a>
            <img src="wide.jpg" alt="Wide Runner 2">
            <span class="amount">79,99</span>
            <div>Wide mesh running shoe, breathable and cushioned.</div>
            <div aria-label="4.8 stars">★★★★★</div><div>Reviews: 2,401</div>
            <div>In stock</div>
          </li>
          <li class="catalog-item">
            <a href="/p/narrow-road">Narrow Road Elite</a>
            <span class="amount">$99</span>
            <p>Narrow road shoe with synthetic upper and stability support.</p>
            <span>available</span>
          </li>
          <li class="catalog-item">
            <a href="/wishlist">Wishlist</a>
            <a href="/product/motion-control-max">Motion Control Max</a>
            <span class="amount">$149.50</span>
            <p>Motion control running shoe with rubber and foam support.</p>
            <span>Notify me</span>
          </li>
        </ul>
        """,
        """
        <section class="listing-item" itemscope itemtype="https://schema.org/Product">
          <a href="../dp/laptop-pro-14"><span itemprop="name">Laptop Pro 14</span></a>
          <img src="../images/laptop14.png" alt="Laptop Pro 14">
          <span itemprop="price">1299.99</span>
          <p>Lightweight laptop for road work and gym bag carry.</p>
          <span>3 reviews</span>
          <span>Coming soon</span>
        </section>
        <section class="listing-item">
          <a href="/product/leather-commuter">Leather Commuter Boot</a>
          <span class="sale-price">$119</span>
          <p>Leather waterproof boot with cushioned foam midsole.</p>
          <span>4 stars</span><span>41 reviews</span>
          <button>Add to cart</button>
        </section>
        <section class="listing-item">
          <h2 class="name">Mesh Gym Slip-On</h2>
          <a href="/shoes/mesh-gym-slip-on">Details</a>
          <span class="cost">89.95</span>
          <p>Breathable mesh gym shoe, neutral fit, rubber outsole.</p>
          <span>Unavailable</span>
        </section>
        """,
        # JSON-LD test page
        """
        <html><head>
        <script type="application/ld+json">
        {"@context":"https://schema.org","@type":"ItemList","itemListElement":[
          {"@type":"ListItem","position":1,"item":{
            "@type":"Product","name":"Brooks Ghost 15",
            "url":"https://example.com/product/brooks-ghost-15",
            "image":"https://example.com/img/ghost15.jpg",
            "offers":{"@type":"Offer","price":"129.95","priceCurrency":"USD","availability":"https://schema.org/InStock"},
            "aggregateRating":{"@type":"AggregateRating","ratingValue":"4.7","reviewCount":"2841"}
          }},
          {"@type":"ListItem","position":2,"item":{
            "@type":"Product","name":"HOKA Clifton 9",
            "url":"https://example.com/product/hoka-clifton-9",
            "offers":{"@type":"Offer","price":"145.00","priceCurrency":"USD"},
            "aggregateRating":{"@type":"AggregateRating","ratingValue":"4.8","reviewCount":"1200"}
          }}
        ]}
        </script>
        </head><body><p>Running shoes</p></body></html>
        """,
    ]


def _run_demo():
    parser = ProductParser()
    base_urls = [
        "https://example.com/shoes",
        "https://shop.example.com/running/shoes",
        "https://gear.example.com/catalog/shoes/",
        "https://example.com/running-shoes",
    ]

    for index, html in enumerate(_sample_html_pages()):
        print("Sample page " + str(index + 1) + " products")
        for product in parser.parse(html, base_urls[index]):
            print(product)
        print("Sample page " + str(index + 1) + " links")
        for link in parser.extract_links(html, base_urls[index]):
            print(link)
        print("")

    print("Price extraction")
    for text in ("$79.99", "$79", "79.99", "USD 79.99", "79,99", "From $79"):
        print(text + " -> " + str(parser.extract_price(text)))

    print("")
    print("Stock detection")
    snippets = (
        "<button>Add to cart</button>",
        "<p>Out of stock</p>",
        "<span>Sold out</span>",
        "<div>Coming soon</div>",
        "<p>Ships in two days</p>",
    )
    for snippet in snippets:
        print(snippet + " -> " + str(parser.detect_stock(snippet)))


if __name__ == "__main__":
    _run_demo()
