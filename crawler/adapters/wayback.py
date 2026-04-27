"""Internet Archive Wayback Machine adapter for product extraction.

The Wayback Machine has archived public web pages since 1996. Its CDX API is
an index over those archived captures: for a URL or wildcard URL pattern, CDX
returns capture metadata such as timestamp, original URL, HTTP status, and MIME
type. The archived HTML itself is fetched separately from the Wayback replay
service.

This adapter uses CDX as a second archived source when Common Crawl has gaps.
It fetches raw archived HTML with the ``id_`` replay modifier so Wayback's
navigation toolbar is not injected into the page before parsing.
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


class WaybackAdapter:
    """Search and fetch archived pages from the Internet Archive."""

    USER_AGENT = "SemanticFieldSearchEngine/1.0"

    def __init__(self, parser, storage):
        self.parser = parser
        self.storage = storage
        self.cdx_api = "http://web.archive.org/cdx/search/cdx"
        self.wayback_base = "http://web.archive.org/web"
        self.last_request_at = 0.0
        self.last_gap_urls = []
        self.last_gap_reports = []
        self.last_products_extracted = 0
        self.last_saved_count = 0
        self.current_category = None

    def search_cdx(self, url_pattern, max_results=50, from_date=None, to_date=None):
        """Return CDX capture records for url_pattern.

        CDX is Wayback's searchable capture index. We ask it for JSON rows
        containing timestamp, original URL, status code, and MIME type, then
        keep only successful text/html captures. The first JSON row is a header.
        """
        params = [
            ("url", str(url_pattern)),
            ("output", "json"),
            ("limit", int(max_results)),
            ("fl", "timestamp,original,statuscode,mimetype"),
            ("filter", "statuscode:200"),
            ("filter", "mimetype:text/html"),
            ("collapse", "urlkey"),
        ]
        if from_date:
            params.append(("from", str(from_date)))
        if to_date:
            params.append(("to", str(to_date)))

        url = self.cdx_api + "?" + urllib.parse.urlencode(params)
        data = self._request_json(url)
        if not isinstance(data, list) or len(data) <= 1:
            return []

        records = []
        for row in data[1:]:
            if not isinstance(row, list) or len(row) < 2:
                continue
            records.append(
                {
                    "timestamp": str(row[0]),
                    "url": str(row[1]),
                    "statuscode": str(row[2]) if len(row) > 2 else "",
                    "mimetype": str(row[3]) if len(row) > 3 else "",
                }
            )
        records.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
        return records

    def fetch_archived(self, url, timestamp=None):
        """Fetch archived HTML for url and return a decoded string or None."""
        if timestamp:
            replay_url = (
                self.wayback_base
                + "/"
                + urllib.parse.quote(str(timestamp), safe="")
                + "id_/"
                + str(url)
            )
        else:
            replay_url = self.wayback_base + "/2/" + str(url)

        request = urllib.request.Request(
            replay_url,
            headers={"User-Agent": self.USER_AGENT},
        )
        self._rate_limit()
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                body = response.read()
                encoding = self._detect_encoding(response.headers, body)
                return body.decode(encoding, errors="replace")
        except urllib.error.HTTPError as error:
            print("Wayback fetch failed: HTTP " + str(error.code) + " " + replay_url)
        except urllib.error.URLError as error:
            print("Wayback fetch failed: " + str(error.reason) + " " + replay_url)
        except TimeoutError:
            print("Wayback fetch timed out: " + replay_url)
        return None

    def fill_gaps(self, urls_not_in_common_crawl, max_age_days=90):
        """Fill Common Crawl URL gaps from recent Wayback snapshots.

        Each URL is searched in CDX, restricted to snapshots no older than
        max_age_days. URLs with no recent capture are recorded as genuine gaps.
        The return value is the number of URLs for which at least one product
        was extracted and saved.
        """
        self.last_gap_urls = []
        self.last_gap_reports = []
        self.last_products_extracted = 0
        self.last_saved_count = 0

        filled_urls = 0
        from_date = self._yyyymmdd(
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=max_age_days)
        )
        to_date = self._yyyymmdd(datetime.datetime.now(datetime.timezone.utc))

        for url in urls_not_in_common_crawl:
            records = self.search_cdx(
                url,
                max_results=10,
                from_date=from_date,
                to_date=to_date,
            )
            fresh_records = [
                record
                for record in records
                if self._snapshot_age_days(record.get("timestamp")) <= float(max_age_days)
            ]
            if not fresh_records:
                self.last_gap_urls.append(str(url))
                self.last_gap_reports.append(
                    {"url": str(url), "status": "genuine_gap", "products_found": 0}
                )
                print("WAYBACK_GAP " + str(url))
                continue

            saved_for_url = 0
            products_for_url = 0
            for record in fresh_records[:1]:
                products = self._fetch_parse_and_save(record, self.current_category, "fresh")
                products_for_url += len(products)
                saved_for_url += self._last_operation_saved

            if products_for_url:
                filled_urls += 1
            self.last_gap_reports.append(
                {
                    "url": str(url),
                    "status": "filled" if products_for_url else "no_products",
                    "products_found": products_for_url,
                    "products_saved": saved_for_url,
                }
            )
        return filled_urls

    def sweep_category(self, category, site_patterns, max_results=100):
        """Search Wayback captures for category patterns and save products.

        Fresh captures are tried first for better price accuracy. Captures older
        than 90 days are still parsed, but saved products are tagged with
        ``data_freshness = "stale"``.
        """
        self.current_category = category
        self.last_products_extracted = 0
        self.last_saved_count = 0
        selected_records = []
        seen = set()
        from_date = self._yyyymmdd(
            datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=90)
        )

        for pattern in site_patterns:
            remaining = int(max_results) - len(selected_records)
            if remaining <= 0:
                break
            fresh_records = self.search_cdx(
                pattern,
                max_results=max(remaining, 1),
                from_date=from_date,
            )
            self._append_unique_records(selected_records, seen, fresh_records, max_results)

        for pattern in site_patterns:
            remaining = int(max_results) - len(selected_records)
            if remaining <= 0:
                break
            older_records = self.search_cdx(pattern, max_results=max(remaining, 1))
            self._append_unique_records(selected_records, seen, older_records, max_results)

        selected_records.sort(key=self._record_priority)

        for index, record in enumerate(selected_records, 1):
            freshness = self._freshness(record.get("timestamp"), max_age_days=90)
            products = self._fetch_parse_and_save(record, category, freshness)
            print(
                "Wayback record "
                + str(index)
                + ": "
                + record.get("url", "")
                + " | "
                + record.get("timestamp", "")
                + " | "
                + freshness
                + " | Products found: "
                + str(len(products))
            )
        return self.last_saved_count

    def _append_unique_records(self, selected_records, seen, records, max_results):
        for record in records:
            key = (record.get("url", ""), record.get("timestamp", ""))
            if key in seen:
                continue
            seen.add(key)
            selected_records.append(record)
            if len(selected_records) >= int(max_results):
                break

    def fill_common_crawl_gaps(self, common_crawl_adapter, category, patterns):
        """Run Common Crawl first, then use Wayback for pages it missed."""
        self.current_category = category

        common_crawl_adapter.get_products(category, patterns)
        missed_urls = []
        for report in getattr(common_crawl_adapter, "last_page_reports", []):
            if report.get("products_found") == 0 and report.get("url"):
                missed_urls.append(report.get("url"))

        if not missed_urls:
            self.last_gap_urls = []
            self.last_gap_reports = []
            return 0

        self.fill_gaps(missed_urls, max_age_days=90)
        return self.last_saved_count

    def _fetch_parse_and_save(self, record, category, freshness):
        self._last_operation_saved = 0
        html = self.fetch_archived(record.get("url", ""), record.get("timestamp"))
        if not html:
            return []

        products = self.parser.parse(html, record.get("url", ""))
        self.last_products_extracted += len(products)
        for product in products:
            if category:
                product["category"] = category
            product["data_freshness"] = freshness
            product["archive_source"] = "wayback"
            product["archive_timestamp"] = record.get("timestamp", "")
            if self.storage.save(product):
                self.last_saved_count += 1
                self._last_operation_saved += 1
        return products

    def _request_json(self, url):
        request = urllib.request.Request(url, headers={"User-Agent": self.USER_AGENT})
        self._rate_limit()
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                raw = response.read().decode("utf-8", errors="replace")
                return json.loads(raw or "[]")
        except urllib.error.HTTPError as error:
            print("Wayback CDX search failed: HTTP " + str(error.code))
        except urllib.error.URLError as error:
            print("Wayback CDX search failed: " + str(error.reason))
        except json.JSONDecodeError as error:
            print("Wayback CDX returned invalid JSON: " + str(error))
        except TimeoutError:
            print("Wayback CDX search timed out")
        return []

    def _rate_limit(self):
        elapsed = time.time() - self.last_request_at
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)
        self.last_request_at = time.time()

    def _record_priority(self, record):
        timestamp = record.get("timestamp", "")
        stale_rank = 0 if self._freshness(timestamp, 90) == "fresh" else 1
        return (stale_rank, self._negative_int(timestamp))

    def _freshness(self, timestamp, max_age_days=90):
        if self._snapshot_age_days(timestamp) <= float(max_age_days):
            return "fresh"
        return "stale"

    def _snapshot_age_days(self, timestamp):
        captured_at = self._parse_wayback_timestamp(timestamp)
        if captured_at is None:
            return float("inf")
        now = datetime.datetime.now(datetime.timezone.utc)
        return (now - captured_at).total_seconds() / 86400.0

    def _parse_wayback_timestamp(self, timestamp):
        text = str(timestamp or "")
        if len(text) < 8:
            return None
        text = (text + "000000")[:14]
        try:
            naive = datetime.datetime.strptime(text, "%Y%m%d%H%M%S")
        except ValueError:
            return None
        return naive.replace(tzinfo=datetime.timezone.utc)

    def _yyyymmdd(self, value):
        return value.strftime("%Y%m%d")

    def _negative_int(self, value):
        try:
            return -int(value)
        except (TypeError, ValueError):
            return 0

    def _detect_encoding(self, headers, body):
        content_type = ""
        if headers:
            content_type = headers.get("Content-Type", "")
        marker = "charset="
        if marker in content_type.lower():
            return content_type.lower().split(marker, 1)[1].split(";", 1)[0].strip()

        head = body[:4096].decode("ascii", errors="ignore").lower()
        index = head.find(marker)
        if index != -1:
            value = head[index + len(marker) : index + len(marker) + 40]
            value = value.split('"', 1)[0].split("'", 1)[0].split(">", 1)[0]
            value = value.split(" ", 1)[0].strip()
            if value:
                return value
        return "utf-8"


def _print_cdx_test(adapter):
    from_date = adapter._yyyymmdd(
        datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=90)
    )
    records = adapter.search_cdx(
        "zappos.com/product/*shoe*",
        max_results=50,
        from_date=from_date,
    )
    print("First 5 Wayback CDX results for zappos.com/product/*shoe*:")
    for record in records[:5]:
        print("  " + record.get("timestamp", "") + " | " + record.get("url", ""))
    return records


def _print_fetch_test(adapter, records):
    if not records:
        print("No CDX records available for fetch test.")
        return
    record = records[0]
    html = adapter.fetch_archived(record.get("url", ""), record.get("timestamp"))
    has_toolbar = "__wb" in (html or "") or "Wayback Machine" in (html or "")
    print("Fetched archived page with id_ modifier; Wayback toolbar present: " + str(has_toolbar))
    print((html or "")[:500])


def _print_sweep_test(adapter):
    saved = adapter.sweep_category("footwear", ["zappos.com/product/*shoe*"], max_results=20)
    print("Wayback footwear sweep saved=" + str(saved))
    print("Products extracted=" + str(adapter.last_products_extracted))
    print("Products found and data_freshness flags:")
    for product in adapter.storage.query(category="footwear")[:20]:
        print(
            "  "
            + str(product.get("name") or "(untitled)")
            + " | "
            + str(product.get("data_freshness") or "unknown")
        )


def _print_common_crawl_gap_test(parser, storage):
    try:
        from crawler.adapters.common_crawl import CommonCrawlAdapter
    except ImportError:
        from adapters.common_crawl import CommonCrawlAdapter

    common = CommonCrawlAdapter(parser, storage)
    wayback = WaybackAdapter(parser, storage)
    patterns = ["zappos.com/product/*shoe*"]
    added = wayback.fill_common_crawl_gaps(common, "footwear", patterns)
    print("Additional products Wayback found after Common Crawl: " + str(added))


def _run_tests():
    try:
        from crawler.parser import ProductParser
        from crawler.storage import ProductStorage
    except ImportError:
        from parser import ProductParser
        from storage import ProductStorage

    parser = ProductParser()
    storage = ProductStorage("data/wayback_products")
    adapter = WaybackAdapter(parser, storage)

    records = _print_cdx_test(adapter)
    _print_fetch_test(adapter, records)
    _print_sweep_test(adapter)
    _print_common_crawl_gap_test(parser, storage)


if __name__ == "__main__":
    _run_tests()
