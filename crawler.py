import requests
import time

from urllib.parse import urljoin
from url_validator import is_safe_url


USER_AGENT = (
    "NovaSearchBot/1.0 "
    "(NovaSearch Educational Project)"
)

MAX_REDIRECTS = 5
REQUEST_TIMEOUT = 10


def crawl_pages(urls):

    results = {}

    for url in urls:

        print("Crawling:", url)

        html = fetch_page(url)

        if html is not None:
            results[url] = html
            print("Successfully Crawled")

        else:
            results[url] = None
            print("Crawling Failed")

        time.sleep(1)

    return results


def fetch_page(url):

    if not is_safe_url(url):
        print("Error: Invalid or unsafe URL")
        return None

    current_url = url

    try:

        for redirect_count in range(MAX_REDIRECTS + 1):

            response = requests.get(
                current_url,
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False
            )

            try:

                if response.status_code in (301, 302, 303, 307, 308):

                    location = response.headers.get("Location")

                    if not location:
                        print("Error: Missing redirect location")
                        return None

                    if redirect_count >= MAX_REDIRECTS:
                        print("Error: Maximum redirects exceeded")
                        return None

                    next_url = urljoin(current_url, location)

                    if not is_safe_url(next_url):
                        print("Error: Unsafe redirect blocked")
                        return None

                    current_url = next_url
                    continue

                if response.status_code == 200:
                    return response.text

                print("HTTP Error:", response.status_code)
                return None

            finally:
                response.close()

        return None

    except requests.exceptions.Timeout:
        print("Error: Request Timeout")
        return None

    except requests.exceptions.ConnectionError:
        print("Error: Connection Failed")
        return None

    except requests.exceptions.RequestException as e:
        print("Request Error:", e)
        return None
