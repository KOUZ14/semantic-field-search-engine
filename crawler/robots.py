import time
import urllib.parse
import urllib.request


class RobotsParser:
    def __init__(self):
        self.cache = {}

    def fetch(self, domain):
        domain = self._normalize_domain(domain)
        if domain in self.cache:
            return self.cache[domain]

        # robots.txt is a site's published crawling policy. Respecting it
        # avoids unwanted load, protects sensitive paths, and keeps crawlers
        # aligned with the site's legal and ethical access rules.
        rules = {
            "disallow": [],
            "allow": [],
            "crawl_delay": 1.0,
        }
        url = "https://" + domain + "/robots.txt"

        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                content = response.read().decode("utf-8", errors="ignore")
        except Exception:
            self.cache[domain] = rules
            return rules

        active_for_all_crawlers = False

        for raw_line in content.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip().lower()
            value = value.strip()

            if key == "user-agent":
                active_for_all_crawlers = value == "*"
                continue

            if not active_for_all_crawlers:
                continue

            if key == "disallow":
                if value:
                    rules["disallow"].append(value)
            elif key == "allow":
                if value:
                    rules["allow"].append(value)
            elif key == "crawl-delay":
                try:
                    rules["crawl_delay"] = float(value)
                except ValueError:
                    pass

        self.cache[domain] = rules
        return rules

    def is_allowed(self, url):
        parsed = urllib.parse.urlparse(url)
        domain = self._normalize_domain(parsed.netloc)
        path = parsed.path or "/"
        rules = self.fetch(domain)

        for allow_rule in rules["allow"]:
            if self._path_matches(path, allow_rule):
                return True

        for disallow_rule in rules["disallow"]:
            if self._path_matches(path, disallow_rule):
                return False

        return True

    def get_delay(self, domain):
        domain = self._normalize_domain(domain)
        rules = self.fetch(domain)
        delay = rules.get("crawl_delay", 1.0)
        if delay < 0.5:
            return 0.5
        return float(delay)

    def _normalize_domain(self, domain):
        domain = domain.strip().lower()
        if "://" in domain:
            domain = urllib.parse.urlparse(domain).netloc
        if "@" in domain:
            domain = domain.rsplit("@", 1)[1]
        return domain

    def _path_matches(self, path, rule):
        if not rule:
            return False
        return path.startswith(rule)


def _print_rules(domain, rules):
    print("Rules for " + domain)
    print("  Crawl-delay: " + str(rules["crawl_delay"]))

    if rules["allow"]:
        print("  Allow rules:")
        for rule in rules["allow"]:
            print("    Allow: " + rule)
    else:
        print("  Allow rules: none")

    if rules["disallow"]:
        print("  Disallow rules:")
        for rule in rules["disallow"]:
            print("    Disallow: " + rule)
    else:
        print("  Disallow rules: none")


def _demo_real_domains():
    parser = RobotsParser()
    domains = [
        "www.python.org",
        "github.com",
        "www.amazon.com",
    ]

    for domain in domains:
        rules = parser.fetch(domain)
        _print_rules(domain, rules)

        print("  URL checks:")
        for path in _build_test_paths(rules):
            url = "https://" + domain + path
            status = "allowed" if parser.is_allowed(url) else "blocked"
            print("    " + url + " -> " + status)
        print("")


def _build_test_paths(rules):
    paths = [
        "/",
        "/robots.txt",
        "/products/example",
    ]

    for rule in rules["allow"]:
        if _is_prefix_rule(rule):
            paths.append(rule)
            break

    for rule in rules["disallow"]:
        if _is_prefix_rule(rule):
            paths.append(rule)
        if len(paths) >= 5:
            break

    while len(paths) < 5:
        paths.append("/sample-" + str(len(paths)))

    return paths[:5]


def _is_prefix_rule(rule):
    return (
        rule.startswith("/")
        and "*" not in rule
        and "$" not in rule
        and "?" not in rule
    )


def _demo_cache():
    parser = RobotsParser()
    calls = {"count": 0}
    original_urlopen = urllib.request.urlopen

    class FakeResponse:
        def read(self):
            return (
                b"User-agent: *\n"
                b"Disallow: /admin\n"
                b"Allow: /admin/help\n"
                b"Crawl-delay: 0.1\n"
            )

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    def fake_urlopen(url, timeout=5):
        calls["count"] += 1
        return FakeResponse()

    urllib.request.urlopen = fake_urlopen
    try:
        first = parser.fetch("example.com")
        second = parser.fetch("example.com")
    finally:
        urllib.request.urlopen = original_urlopen

    print("Cache test")
    _print_rules("example.com", first)
    print("  Same parsed object from cache: " + str(first is second))
    print("  Network requests: " + str(calls["count"]))


if __name__ == "__main__":
    # robots.txt is a site's published crawling policy. Respecting it avoids
    # unwanted load, protects private or sensitive paths, and keeps crawlers
    # aligned with the site's legal and ethical access rules.
    start = time.time()
    _demo_real_domains()
    _demo_cache()
    print("Completed in " + str(round(time.time() - start, 2)) + " seconds")
