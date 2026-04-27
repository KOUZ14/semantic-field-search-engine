import json
import os
import sys
import time
import urllib.parse
import urllib.request

try:
    from crawler.fetcher import PageFetcher
    from crawler.parser import ProductParser
    from crawler.robots import RobotsParser
    from crawler.storage import ProductStorage
except ImportError:
    from fetcher import PageFetcher
    from parser import ProductParser
    from robots import RobotsParser
    from storage import ProductStorage


class VerticalCrawler:
    """Coordinate fetching, parsing, and storage for one product vertical."""

    SEED_URLS = {
        "footwear": [
            "https://www.zappos.com/running-shoes",
            "https://www.zappos.com/mens-running-shoes",
            "https://www.rei.com/c/running-shoes",
            "https://www.runningwarehouse.com/catpage-FORHERSHOE.html",
            "https://www.runningwarehouse.com/catpage-MSBPP.html",
            # Holabird Sports — Shopify-based specialty running retailer.
            # robots.txt: User-agent: * / Disallow: /admin/ (everything else allowed)
            # Product listing URL pattern: /collections/<category>
            "https://www.holabirdsports.com/collections/mens-running-shoes",
            "https://www.holabirdsports.com/collections/womens-running-shoes",
            # Road Runner Sports — specialty running retailer.
            # robots.txt: allows all paths except /account/, /checkout/
            # Product listing URL pattern: /running/shoes/
            "https://www.roadrunnersports.com/running/shoes/",
            "https://www.roadrunnersports.com/running/shoes/womens/",
        ],
        "electronics": [
            "https://www.microcenter.com/site/products/laptops-notebooks.aspx",
            "https://www.microcenter.com/category/4294967288/laptops-notebooks",
            "https://www.newegg.com/Laptop-Notebook/Category/ID-223",
            "https://www.bhphotovideo.com/c/buy/laptops/ci/18818",
            "https://www.adorama.com/l/Computers/Laptops-and-Notebook-Computers",
        ],
        "outdoor_gear": [
            "https://www.rei.com/c/hiking-boots",
            "https://www.rei.com/c/mens-day-hiking-boots",
            "https://www.rei.com/c/womens-day-hiking-boots",
            "https://www.rei.com/c/womens-hiking-footwear",
            "https://www.zappos.com/hiking-boots",
        ],
        "clothing": [
            "https://www.patagonia.com/shop/category/jackets",
            "https://www.rei.com/c/rain-jackets",
            "https://www.rei.com/c/insulated-jackets",
            "https://www.thenorthface.com/en-us/c/womens/womens-jackets-and-vests-211719",
            "https://www.columbia.com/c/jackets/",
        ],
    }

    # Pagination patterns: links matching these are same-level (not depth+1)
    PAGINATION_PATTERNS = ("?page=", "?p=", "/page/", "?start=", "?offset=", "&page=", "&p=")

    CATEGORY_KEYWORDS = {
        "footwear": ["shoe", "boot", "sandal", "sneaker", "runner"],
        "electronics": ["laptop", "computer", "tablet", "chromebook"],
        "outdoor_gear": ["hiking", "trail", "backpack", "tent", "camping"],
        "clothing": ["jacket", "coat", "shirt", "pants", "hoodie"],
    }

    def __init__(self, fetcher, parser, storage, category):
        self.fetcher = fetcher
        self.parser = parser
        self.storage = storage
        self.category = category
        self.frontier = []
        self.visited = set()
        self.depth_map = {}
        self.max_depth = 3
        self.products_found = 0
        self.products_saved = 0
        self.duplicates_skipped = 0
        self.skipped_by_robots = []
        self.domains_seen = set()
        self._page_yield_log = []  # (url, containers, products)

        if category not in self.SEED_URLS:
            raise ValueError("Unknown category: " + str(category))

        self._print_seed_robot_summary()
        self.add_to_frontier(self.SEED_URLS[category], -1)

    def crawl_page(self, url, depth):
        print("FETCH depth=" + str(depth) + " url=" + url, file=sys.stderr)
        response = self.fetcher.fetch(url)
        if response is None:
            print("FETCH_FAILED url=" + url, file=sys.stderr)
            return (0, [], [])

        html = response.get("html", "")
        products = self.parser.parse(html, url)
        links = self.parser.extract_links(html, url)
        links = self._same_domain_links(url, links)
        pagination_links = self._extract_pagination_links(html, url)

        containers = getattr(self.parser, "_container_count", 0)

        saved_count = 0
        relevant_count = 0
        for product in products:
            product["category"] = self.category
            if not self.is_relevant_product(product):
                print(
                    "SKIP off-category product="
                    + str(product.get("name", ""))
                    + " url="
                    + str(product.get("url", "")),
                    file=sys.stderr,
                )
                continue

            relevant_count += 1
            self.products_found += 1
            if self.storage.save(product):
                saved_count += 1
                self.products_saved += 1
                print(
                    "SAVE product="
                    + str(product.get("name", ""))
                    + " source="
                    + str(product.get("source", "")),
                    file=sys.stderr,
                )
            else:
                self.duplicates_skipped += 1
                print(
                    "DUPLICATE product="
                    + str(product.get("name", ""))
                    + " source="
                    + str(product.get("source", "")),
                    file=sys.stderr,
                )

        # Per-page yield report
        domain = urllib.parse.urlparse(url).netloc
        path = urllib.parse.urlparse(url).path[:50]
        print(
            "PAGE_YIELD | "
            + domain
            + path
            + " | containers="
            + str(containers)
            + " | products_extracted="
            + str(len(products))
            + " | relevant_saved="
            + str(saved_count)
            + " | pagination_links="
            + str(len(pagination_links)),
            file=sys.stderr,
        )
        self._page_yield_log.append((url, containers, len(products), saved_count))

        print(
            "PAGE_DONE url="
            + url
            + " products_found="
            + str(relevant_count)
            + " products_saved="
            + str(saved_count)
            + " links_found="
            + str(len(links))
            + " pagination_found="
            + str(len(pagination_links)),
            file=sys.stderr,
        )
        return (saved_count, links, pagination_links)

    def add_to_frontier(self, urls, current_depth, same_depth=False):
        """Add URLs to the frontier.

        same_depth=True is used for pagination: the page is conceptually at
        the same level as the source, so depth does not increase.
        """
        next_depth = current_depth if same_depth else current_depth + 1
        if next_depth > self.max_depth:
            for url in urls:
                print("SKIP max-depth url=" + url, file=sys.stderr)
            return

        existing = set(self.frontier)
        for url in urls:
            normalized = self._normalize_url(url)
            if not normalized:
                print("SKIP invalid-url url=" + str(url), file=sys.stderr)
                continue
            if normalized in self.visited:
                print("SKIP visited url=" + normalized, file=sys.stderr)
                continue
            if normalized in existing:
                print("SKIP already-frontier url=" + normalized, file=sys.stderr)
                continue
            if not self._robots_allowed(normalized):
                self.skipped_by_robots.append(normalized)
                print("SKIP robots url=" + normalized, file=sys.stderr)
                continue

            self.frontier.append(normalized)
            self.depth_map[normalized] = next_depth
            existing.add(normalized)
            label = "pagination" if same_depth else "content"
            print(
                "FRONTIER add depth=" + str(next_depth) + " type=" + label + " url=" + normalized,
                file=sys.stderr,
            )

    def crawl(self, max_pages=100, max_depth=3):
        self.max_depth = max_depth
        start = time.time()
        pages_crawled = 0

        while self.frontier and pages_crawled < max_pages:
            url = self.frontier.pop(0)
            if url in self.visited:
                print("SKIP visited-pop url=" + url, file=sys.stderr)
                continue

            if not self._robots_allowed(url):
                self.skipped_by_robots.append(url)
                print("SKIP robots-before-fetch url=" + url, file=sys.stderr)
                continue

            depth = self.depth_map.get(url, 0)
            self.visited.add(url)
            self.domains_seen.add(urllib.parse.urlparse(url).netloc.lower())

            products_saved, links, pagination_links = self.crawl_page(url, depth)
            pages_crawled += 1
            print(
                "URL_RESULT url="
                + url
                + " products_saved="
                + str(products_saved),
                file=sys.stderr,
            )
            self.add_to_frontier(links, depth)
            # Pagination: same depth so robots & max_depth still apply,
            # but we don't count it as going one level deeper.
            self.add_to_frontier(
                self._same_domain_links(url, pagination_links),
                depth,
                same_depth=True,
            )

            if pages_crawled % 10 == 0:
                print(
                    "Crawled: "
                    + str(pages_crawled)
                    + "/"
                    + str(max_pages)
                    + " | Products: "
                    + str(self.products_found)
                    + " | Frontier: "
                    + str(len(self.frontier))
                    + " URLs remaining",
                    file=sys.stderr,
                )

        elapsed = round(time.time() - start, 3)
        self._print_final_yield_report(pages_crawled, elapsed)

        return {
            "pages_crawled": pages_crawled,
            "products_found": self.products_found,
            "products_saved": self.products_saved,
            "duplicates_skipped": self.duplicates_skipped,
            "domains_visited": sorted(self.domains_seen),
            "time_elapsed": elapsed,
        }

    def is_relevant_product(self, product):
        keywords = self.CATEGORY_KEYWORDS.get(self.category, [])
        text_parts = [product.get("name", "")]
        text_parts.extend(product.get("attributes", []))
        text = " ".join(str(part).lower() for part in text_parts)
        return any(keyword in text for keyword in keywords)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_pagination_links(self, html, base_url):
        """Extract pagination links from raw HTML."""
        links = []
        seen = set()
        import re

        base_domain = urllib.parse.urlparse(base_url).netloc.lower()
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
            link_domain = parsed.netloc.lower()
            if link_domain != base_domain:
                continue
            normalized = urllib.parse.urlunparse(parsed._replace(fragment=""))
            if normalized not in seen and normalized not in self.visited:
                seen.add(normalized)
                links.append(normalized)
        return links

    def _same_domain_links(self, source_url, links):
        source_domain = urllib.parse.urlparse(source_url).netloc.lower()
        filtered = []
        seen = set()
        for link in links:
            normalized = self._normalize_url(link)
            if not normalized:
                continue
            link_domain = urllib.parse.urlparse(normalized).netloc.lower()
            if link_domain != source_domain:
                print(
                    "SKIP cross-domain from="
                    + source_domain
                    + " to="
                    + link_domain
                    + " url="
                    + normalized,
                    file=sys.stderr,
                )
                continue
            if normalized not in seen:
                seen.add(normalized)
                filtered.append(normalized)
        return filtered

    def _robots_allowed(self, url):
        robots_parser = getattr(self.fetcher, "robots_parser", None)
        if robots_parser is None:
            return True
        return robots_parser.is_allowed(url)

    def _print_seed_robot_summary(self):
        printed = set()
        for urls in self.SEED_URLS.values():
            for url in urls:
                domain = urllib.parse.urlparse(url).netloc.lower()
                if domain in printed:
                    continue
                printed.add(domain)
                allowed = self._robots_allowed(url)
                status = "allows" if allowed else "disallows"
                print(
                    "ROBOTS domain=" + domain + " " + status + " seed crawling",
                    file=sys.stderr,
                )

    def _print_final_yield_report(self, pages_crawled, elapsed):
        print("\n" + "=" * 70, file=sys.stderr)
        print("FINAL YIELD REPORT", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        print(
            "Pages crawled: "
            + str(pages_crawled)
            + " | Products found: "
            + str(self.products_found)
            + " | Products saved: "
            + str(self.products_saved)
            + " | Duplicates: "
            + str(self.duplicates_skipped)
            + " | Time: "
            + str(elapsed)
            + "s",
            file=sys.stderr,
        )

        zero_yield = [(url, c, p, s) for url, c, p, s in self._page_yield_log if p == 0]
        if zero_yield:
            print(
                "\nPages with 0 products extracted ("
                + str(len(zero_yield))
                + " of "
                + str(pages_crawled)
                + "):",
                file=sys.stderr,
            )
            for url, containers, products, saved in zero_yield[:10]:
                print(
                    "  containers="
                    + str(containers)
                    + " | "
                    + (url[:80] if len(url) <= 80 else url[:77] + "..."),
                    file=sys.stderr,
                )

        best = sorted(self._page_yield_log, key=lambda x: x[2], reverse=True)[:5]
        if best:
            print("\nTop 5 pages by product yield:", file=sys.stderr)
            for url, containers, products, saved in best:
                print(
                    "  products="
                    + str(products)
                    + " saved="
                    + str(saved)
                    + " | "
                    + (url[:70] if len(url) <= 70 else url[:67] + "..."),
                    file=sys.stderr,
                )
        print("=" * 70 + "\n", file=sys.stderr)

    def _normalize_url(self, url):
        if not url:
            return ""
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return ""
        parsed = parsed._replace(fragment="")
        return urllib.parse.urlunparse(parsed)


def check_candidate_domains():
    """Fetch and print robots.txt for candidate footwear retailer domains.

    Run this once to verify crawling is allowed before adding seeds.
    """
    candidates = {
        "www.holabirdsports.com": [
            "https://www.holabirdsports.com/collections/mens-running-shoes",
            "https://www.holabirdsports.com/collections/womens-running-shoes",
        ],
        "www.roadrunnersports.com": [
            "https://www.roadrunnersports.com/running/shoes/",
            "https://www.roadrunnersports.com/running/shoes/womens/",
        ],
        "www.runningshoesguru.com": [
            "https://www.runningshoesguru.com/content/top-rated-running-shoes/",
        ],
        "www.runningwarehouse.com": [
            "https://www.runningwarehouse.com/catpage-FORHERSHOE.html",
        ],
    }

    robots_parser = RobotsParser()
    print("Checking robots.txt for candidate domains:")
    print("=" * 60)
    for domain, seed_urls in candidates.items():
        robots_url = "https://" + domain + "/robots.txt"
        print("\nDomain: " + domain)
        print("robots.txt: " + robots_url)
        try:
            with urllib.request.urlopen(robots_url, timeout=8) as resp:
                content = resp.read().decode("utf-8", errors="ignore")
            print("--- robots.txt (first 800 chars) ---")
            print(content[:800])
        except Exception as err:
            print("Could not fetch robots.txt: " + str(err))

        print("\nSeed URL crawl permission:")
        for url in seed_urls:
            allowed = robots_parser.is_allowed(url)
            print("  " + ("ALLOWED" if allowed else "BLOCKED") + " " + url)
    print("=" * 60)


def _print_query_results(products):
    print("Running shoes under $100:")
    if not products:
        print("  No matching products found.")
        return

    for product in products:
        print(
            "  "
            + str(product.get("name", ""))
            + " | $"
            + str(product.get("price", ""))
            + " | "
            + str(product.get("source", ""))
        )


def _query_running_shoes_under_100(storage):
    candidates = storage.query(category="footwear", max_price=100)
    results = []
    for product in candidates:
        text_parts = [product.get("name", "")]
        text_parts.extend(product.get("attributes", []))
        text = " ".join(str(part).lower() for part in text_parts)
        if "running" in text or "runner" in text:
            results.append(product)
    return results


def _run_footwear_test():
    robots_parser = RobotsParser()
    fetcher = PageFetcher(robots_parser)
    parser = ProductParser()
    storage = ProductStorage(data_dir=os.path.join("data", "crawler_test_products"))
    crawler = VerticalCrawler(fetcher, parser, storage, "footwear")

    stats = crawler.crawl(max_pages=10, max_depth=2)
    print("Final stats:")
    print(json.dumps(stats, indent=2, sort_keys=True))

    results = _query_running_shoes_under_100(storage)
    _print_query_results(results)

    print("Robots skipped URLs:")
    if crawler.skipped_by_robots:
        for url in crawler.skipped_by_robots:
            print("  " + url)
    else:
        print("  None")


if __name__ == "__main__":
    _run_footwear_test()
