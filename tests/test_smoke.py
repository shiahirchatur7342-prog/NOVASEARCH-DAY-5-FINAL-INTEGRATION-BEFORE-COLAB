from unittest.mock import patch
import requests
import app as app_module
import crawler


def test_pages_render():
    client = app_module.app.test_client()
    for path in ("/", "/crawl", "/documents"):
        resp = client.get(path)
        assert resp.status_code == 200


def test_search_post_and_api_search():
    client = app_module.app.test_client()
    post_resp = client.post("/", data={"search": "python search"})
    assert post_resp.status_code == 200

    api_resp = client.get("/api/search?q=python")
    assert api_resp.status_code in (200, 400)


def test_url_normalization_and_rate_limit_helper():
    if hasattr(crawler, "normalize_url"):
        assert crawler.normalize_url("HTTPS://Example.com/path/#top") == "https://example.com/path"
    if hasattr(crawler, "get_domain_retry_after"):
        assert crawler.get_domain_retry_after("https://example.com/a", min_interval=0) == 0.0


def test_fetch_page_with_status_timeout_mock():
    if not hasattr(crawler, "fetch_page_with_status"):
        return
    with patch("crawler.requests.get", side_effect=requests.exceptions.Timeout):
        res = crawler.fetch_page_with_status(
            "https://timeout-test.example/page",
            check_rate_limit=False,
        )
    assert res["ok"] is False
    assert res["reason"] == "timeout"


def test_fetch_page_with_status_size_limit_mock():
    if not hasattr(crawler, "fetch_page_with_status"):
        return

    class FakeResponse:
        status_code = 200
        url = "https://big-test.example/page"
        headers = {"Content-Length": str(3 * 1024 * 1024)}
        encoding = "utf-8"
        apparent_encoding = "utf-8"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_content(self, chunk_size=16384):
            yield b"a" * (3 * 1024 * 1024)

    with patch("crawler.requests.get", return_value=FakeResponse()):
        res = crawler.fetch_page_with_status(
            "https://big-test.example/page",
            max_bytes=2 * 1024 * 1024,
            check_rate_limit=False,
        )
    assert res["ok"] is False
    assert res["reason"] == "size_exceeded"