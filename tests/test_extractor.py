import unittest

from extractor import extract_content


class ExtractorTests(unittest.TestCase):

    def test_extracts_title_headings_paragraphs_and_links(self):
        html = """<!doctype html><html><head><title>NovaSearch Test Page</title></head>
        <body><h1>Main Heading</h1><h2>Sub Heading</h2>
        <p>First paragraph.</p><p>Second paragraph.</p>
        <script>ignore this text</script><a href="/about">About</a>
        <a href="https://example.org/page">External</a>
        <a href="javascript:void(0)">Bad link</a></body></html>"""

        result = extract_content(
            html,
            base_url="https://example.com/root/"
        )

        self.assertEqual(result["title"], "NovaSearch Test Page")
        self.assertEqual(
            result["headings"],
            ["Main Heading", "Sub Heading"]
        )
        self.assertEqual(
            result["paragraphs"],
            ["First paragraph.", "Second paragraph."]
        )
        self.assertEqual(
            result["links"],
            [
                "https://example.com/about",
                "https://example.org/page"
            ]
        )

    def test_rejects_empty_html(self):
        with self.assertRaises(ValueError):
            extract_content("")

    def test_rejects_non_string_html(self):
        with self.assertRaises(ValueError):
            extract_content(None)

    def test_rejects_whitespace_html(self):
        with self.assertRaises(ValueError):
            extract_content("   ")

    def test_removes_duplicate_links(self):
        html = """
        <a href="/about">About</a>
        <a href="/about">About Again</a>
        """

        result = extract_content(
            html,
            base_url="https://example.com"
        )

        self.assertEqual(
            result["links"],
            ["https://example.com/about"]
        )

    def test_rejects_unsafe_link_schemes(self):
        html = """
        <a href="javascript:void(0)">JavaScript</a>
        <a href="mailto:test@example.com">Email</a>
        <a href="data:text/html,test">Data</a>
        """

        result = extract_content(html)

        self.assertEqual(result["links"], [])

    def test_removes_empty_headings_and_paragraphs(self):
        html = """
        <h1>   </h1>
        <h2>Valid Heading</h2>
        <p>   </p>
        <p>Valid Paragraph</p>
        """

        result = extract_content(html)

        self.assertEqual(
            result["headings"],
            ["Valid Heading"]
        )
        self.assertEqual(
            result["paragraphs"],
            ["Valid Paragraph"]
        )


if __name__ == "__main__":
    unittest.main()