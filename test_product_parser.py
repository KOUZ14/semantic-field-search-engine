import unittest

from crawler.parser import ProductParser, _sample_html_pages


class ProductParserTest(unittest.TestCase):
    def setUp(self):
        self.parser = ProductParser()

    def test_sample_pages_extract_products(self):
        base_urls = [
            "https://example.com/shoes",
            "https://shop.example.com/running/shoes",
            "https://gear.example.com/catalog/shoes/",
        ]

        expected_names = [
            ["Road Runner Mesh Shoe", "Trail Guard Hiking Boot", "Gym Flex Trainer"],
            ["Wide Runner 2", "Narrow Road Elite", "Motion Control Max"],
            ["Laptop Pro 14", "Leather Commuter Boot", "Mesh Gym Slip-On"],
        ]

        for html, base_url, names in zip(_sample_html_pages(), base_urls, expected_names):
            products = self.parser.parse(html, base_url)
            self.assertEqual([product["name"] for product in products], names)
            self.assertEqual(len(products), 3)

    def test_extract_price_variants(self):
        cases = {
            "$79.99": 79.99,
            "$79": 79.0,
            "79.99": 79.99,
            "USD 79.99": 79.99,
            "79,99": 79.99,
            "From $79": 79.0,
        }

        for text, expected in cases.items():
            self.assertEqual(self.parser.extract_price(text), expected)

    def test_detect_stock_variants(self):
        cases = {
            "<button>Add to cart</button>": True,
            "<p>Out of stock</p>": False,
            "<span>Sold out</span>": False,
            "<div>Coming soon</div>": False,
            "<p>Ships in two days</p>": True,
        }

        for html, expected in cases.items():
            self.assertEqual(self.parser.detect_stock(html), expected)

    def test_extract_links_filters_and_deduplicates(self):
        html = """
        <a href="/product/road-runner">Road Runner</a>
        <a href="/product/road-runner">Duplicate</a>
        <a href="/cart">Cart</a>
        <a href="/shoes/running">Running Shoes</a>
        <a href="/account">Account</a>
        """

        self.assertEqual(
            self.parser.extract_links(html, "https://example.com"),
            [
                "https://example.com/product/road-runner",
                "https://example.com/shoes/running",
            ],
        )


if __name__ == "__main__":
    unittest.main()
