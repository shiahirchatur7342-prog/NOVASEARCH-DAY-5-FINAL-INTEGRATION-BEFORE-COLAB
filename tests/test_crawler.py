import unittest
from unittest.mock import Mock, patch

import requests

from crawler import fetch_page, crawl_pages


class CrawlerTests(unittest.TestCase):

    @patch("crawler.is_safe_url", return_value=True)
    @patch("crawler.requests.get")
    def test_fetch_page_success(self, mock_get, mock_safe):
        mock_get.return_value = Mock(
            status_code=200,
            text="<html>ok</html>"
        )

        result = fetch_page("https://example.com")

        self.assertEqual(result, "<html>ok</html>")
        mock_get.assert_called_once()

    @patch("crawler.is_safe_url", return_value=True)
    @patch("crawler.requests.get")
    def test_fetch_page_http_error(self, mock_get, mock_safe):
        mock_get.return_value = Mock(
            status_code=404,
            text="not found"
        )

        self.assertIsNone(
            fetch_page("https://example.com/missing")
        )

    @patch("crawler.is_safe_url", return_value=True)
    @patch("crawler.requests.get",
           side_effect=requests.exceptions.Timeout)
    def test_fetch_page_timeout(self, mock_get, mock_safe):
        self.assertIsNone(fetch_page("https://example.com"))

    @patch("crawler.fetch_page",
           side_effect=["<html>one</html>", None])
    @patch("crawler.time.sleep")
    def test_crawl_pages_collects_success_and_failure(
        self, _sleep, mock_fetch
    ):
        result = crawl_pages([
            "https://one.example",
            "https://two.example"
        ])

        self.assertEqual(
            result["https://one.example"],
            "<html>one</html>"
        )

        self.assertIsNone(result["https://two.example"])
        self.assertEqual(mock_fetch.call_count, 2)

    # Redirect Tests

    @patch("crawler.is_safe_url", return_value=True)
    @patch("crawler.requests.get")
    def test_allows_safe_redirect(self, mock_get, mock_safe):

        redirect = Mock(
            status_code=302,
            headers={"Location": "https://example.org"}
        )

        success = Mock(
            status_code=200,
            text="<html>redirect success</html>"
        )

        mock_get.side_effect = [redirect, success]

        result = fetch_page("https://example.com")

        self.assertEqual(
            result,
            "<html>redirect success</html>"
        )

        self.assertEqual(mock_get.call_count, 2)
        self.assertTrue(mock_safe.call_count >= 2)

    @patch("crawler.is_safe_url", side_effect=[True, False])
    @patch("crawler.requests.get")
    def test_blocks_unsafe_redirect(self, mock_get, mock_safe):

        redirect = Mock(
            status_code=302,
            headers={"Location": "http://127.0.0.1"}
        )

        mock_get.return_value = redirect

        result = fetch_page("https://example.com")

        self.assertIsNone(result)
        mock_get.assert_called_once()

    @patch("crawler.is_safe_url", return_value=True)
    @patch("crawler.requests.get")
    def test_rejects_missing_redirect_location(
        self, mock_get, mock_safe
    ):

        mock_get.return_value = Mock(
            status_code=302,
            headers={}
        )

        self.assertIsNone(fetch_page("https://example.com"))

    @patch("crawler.is_safe_url", return_value=True)
    @patch("crawler.requests.get")
    def test_rejects_too_many_redirects(
        self, mock_get, mock_safe
    ):

        mock_get.return_value = Mock(
            status_code=302,
            headers={"Location": "https://example.com/next"}
        )

        result = fetch_page("https://example.com")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 6)

    @patch("crawler.requests.get")
    @patch("crawler.is_safe_url", return_value=False)
    def test_rejects_unsafe_initial_url(
        self, mock_safe, mock_get
    ):

        result = fetch_page("http://127.0.0.1")

        self.assertIsNone(result)
        mock_get.assert_not_called()


if __name__ == "__main__":
    unittest.main()