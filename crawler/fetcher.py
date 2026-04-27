import datetime
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    from crawler.robots import RobotsParser
except ImportError:
    from robots import RobotsParser


class PageFetcher:
    def __init__(self, robots_parser, rate_limiter=None):
        self.robots_parser = robots_parser
        self.rate_limiter = rate_limiter
        self.last_request = {}

    def wait_if_needed(self, domain):
        domain = self._normalize_domain(domain)
        crawl_delay = self.robots_parser.get_delay(domain)
        now = time.time()
        previous_request = self.last_request.get(domain)

        if previous_request is not None:
            time_since = now - previous_request
            if time_since < crawl_delay:
                sleep_for = crawl_delay - time_since
                print(
                    "Rate limit " + domain + ": sleeping " + str(round(sleep_for, 2)) + "s",
                    file=sys.stderr,
                )
                time.sleep(sleep_for)

        self.last_request[domain] = time.time()

    def fetch(self, url, retries=3):
        parsed = urllib.parse.urlparse(url)
        domain = self._normalize_domain(parsed.netloc)

        if not self.robots_parser.is_allowed(url):
            print("Blocked by robots.txt: " + url, file=sys.stderr)
            return None

        for attempt in range(1, retries + 1):
            self.wait_if_needed(domain)
            print(
                "Request " + url + " attempt " + str(attempt) + "/" + str(retries),
                file=sys.stderr,
            )

            request = urllib.request.Request(
                url,
                headers={"User-Agent": "SemanticFieldSearchBot/1.0"},
            )

            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    status = response.getcode()
                    html_bytes = response.read()
                    encoding = self.detect_encoding(response.headers, html_bytes)
                    html = html_bytes.decode(encoding)
                    print(
                        "Response " + url + " status " + str(status),
                        file=sys.stderr,
                    )
                    return {
                        "url": url,
                        "status": status,
                        "html": html,
                        "encoding": encoding,
                        "fetched_at": datetime.datetime.now(
                            datetime.timezone.utc
                        ).isoformat(),
                    }
            except urllib.error.HTTPError as error:
                self._log_failure(url, attempt, retries, "HTTP " + str(error.code))
            except urllib.error.URLError as error:
                self._log_failure(url, attempt, retries, "URL error: " + str(error.reason))
            except socket.timeout:
                self._log_failure(url, attempt, retries, "timeout")
            except UnicodeDecodeError as error:
                self._log_failure(url, attempt, retries, "decode error: " + str(error))

            if attempt < retries:
                time.sleep(2)

        return None

    def detect_encoding(self, response_headers, html_bytes):
        content_type = response_headers.get("Content-Type", "")
        charset = self._charset_from_content_type(content_type)
        if charset:
            return charset

        head = html_bytes[:4096].decode("ascii", errors="ignore")
        match = re.search(
            r"<meta\s+[^>]*charset\s*=\s*['\"]?\s*([a-zA-Z0-9._:-]+)",
            head,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).lower()

        return "utf-8"

    def _charset_from_content_type(self, content_type):
        for part in content_type.split(";"):
            key_value = part.strip().split("=", 1)
            if len(key_value) != 2:
                continue
            key, value = key_value
            if key.strip().lower() == "charset":
                return value.strip().strip("\"'").lower()
        return None

    def _log_failure(self, url, attempt, retries, reason):
        print(
            "Failure "
            + url
            + " attempt "
            + str(attempt)
            + "/"
            + str(retries)
            + ": "
            + reason,
            file=sys.stderr,
        )

    def _normalize_domain(self, domain):
        domain = domain.strip().lower()
        if "://" in domain:
            domain = urllib.parse.urlparse(domain).netloc
        if "@" in domain:
            domain = domain.rsplit("@", 1)[1]
        return domain


def _print_fetch_summary(fetcher, url):
    response = fetcher.fetch(url)
    if response is None:
        print(url + " -> fetch failed or blocked")
        return

    byte_length = len(response["html"].encode(response["encoding"], errors="replace"))
    print(
        url
        + " -> status "
        + str(response["status"])
        + ", bytes "
        + str(byte_length)
        + ", encoding "
        + response["encoding"]
    )


def _demo_product_category_pages():
    parser = RobotsParser()
    fetcher = PageFetcher(parser)
    urls = [
        "https://books.toscrape.com/catalogue/category/books/travel_2/index.html",
        "https://books.toscrape.com/catalogue/category/books/mystery_3/index.html",
        "https://books.toscrape.com/catalogue/category/books/historical-fiction_4/index.html",
    ]

    for url in urls:
        _print_fetch_summary(fetcher, url)


def _demo_rate_limiting():
    parser = RobotsParser()
    fetcher = PageFetcher(parser)
    url = "https://books.toscrape.com/catalogue/category/books/travel_2/index.html"
    domain = urllib.parse.urlparse(url).netloc
    delay = parser.get_delay(domain)
    print("Rate limit demo for " + domain + " crawl delay " + str(delay) + "s")

    request_times = []
    for _ in range(3):
        fetcher.fetch(url, retries=1)
        request_times.append(fetcher.last_request[domain])

    for index in range(1, len(request_times)):
        gap = request_times[index] - request_times[index - 1]
        print("Request gap " + str(index) + ": " + str(round(gap, 2)) + "s")


if __name__ == "__main__":
    _demo_product_category_pages()
    _demo_rate_limiting()
