import re
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime
from math import log
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup


class TextPreprocessor:
    def __init__(self):
        self.stopwords = {
            "is", "are", "am", "the", "a", "an", "and",
            "or", "of", "in", "to", "for", "on", "with", "it", "this", "that"
        }

    def process(self, text: str) -> dict:
        text = (text or "").lower()
        cleaned_text = re.sub(r"[^a-z0-9\s]", " ", text)
        tokens = cleaned_text.split()
        filtered_tokens = [w for w in tokens if w not in self.stopwords]
        return {
            "cleaned_text": " ".join(filtered_tokens),
            "tokens": tokens,
            "filtered_tokens": filtered_tokens,
        }


class SearchIndexer:
    def __init__(self):
        self.inverted_index = defaultdict(dict)
        self.documents = {}
        self.document_lengths = {}
        self.total_documents = 0

    def add_document(self, document: dict):
        doc_id = document["id"]
        tokens = [t.lower() for t in document.get("tokens", [])]

        tf = {}
        for word in tokens:
            tf[word] = tf.get(word, 0) + 1

        for word, freq in tf.items():
            self.inverted_index[word][doc_id] = freq

        self.documents[doc_id] = document
        self.document_lengths[doc_id] = len(tokens)
        self.total_documents = len(self.documents)

    def build_index(self, documents: list):
        for doc in documents:
            self.add_document(doc)

    def get_document_frequency(self, word: str) -> int:
        return len(self.inverted_index.get(word.lower(), {}))

    def get_term_frequency(self, word: str, doc_id: str) -> int:
        return self.inverted_index.get(word.lower(), {}).get(doc_id, 0)

    def calculate_idf(self, word: str) -> float:
        df = self.get_document_frequency(word)
        if df == 0:
            return 0.0
        return log((self.total_documents + 1) / (df + 1)) + 1.0


class BM25Ranker:
    def __init__(self, indexer: SearchIndexer, k1: float = 1.5, b: float = 0.75):
        self.indexer = indexer
        self.k1 = k1
        self.b = b
        self.total_documents = indexer.total_documents
        self.avg_doc_len = (
            sum(indexer.document_lengths.values()) / self.total_documents
            if self.total_documents else 0.0
        )

    def refresh_stats(self):
        self.total_documents = self.indexer.total_documents
        self.avg_doc_len = (
            sum(self.indexer.document_lengths.values()) / self.total_documents
            if self.total_documents else 0.0
        )

    def calculate_score(self, word: str, doc_id: str) -> float:
        word = word.lower()
        tf = self.indexer.get_term_frequency(word, doc_id)
        if tf == 0 or self.avg_doc_len == 0:
            return 0.0
        doc_len = self.indexer.document_lengths[doc_id]
        idf = self.indexer.calculate_idf(word)
        denom = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_len))
        return idf * (tf * (self.k1 + 1)) / denom

    def rank(self, query_tokens: list) -> list:
        self.refresh_stats()
        scores = defaultdict(float)

        for word in query_tokens:
            word = word.lower()
            for doc_id in self.indexer.inverted_index.get(word, {}):
                scores[doc_id] += self.calculate_score(word, doc_id)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for doc_id, score in ranked:
            doc = self.indexer.documents[doc_id]
            results.append({
                "id": doc_id,
                "title": doc.get("title", ""),
                "url": doc.get("url", ""),
                "snippet": (doc.get("text", "")[:220] + "...") if doc.get("text") else "",
                "relevance_score": round(score, 4),
            })
        return results


class NovaSearchEngine:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.indexer = SearchIndexer()
        self.ranker = BM25Ranker(self.indexer)

    def add_document(self, url: str, title: str, text: str, doc_id: str | None = None):
        processed = self.preprocessor.process(f"{title} {text}")
        doc = {
            "id": doc_id or str(uuid.uuid4()),
            "url": url,
            "title": title,
            "text": text,
            "tokens": processed["filtered_tokens"],
            "created_at": datetime.utcnow().isoformat(),
        }
        self.indexer.add_document(doc)
        return doc["id"]

    def search(self, query: str, limit: int = 10) -> list:
        if not isinstance(query, str) or not query.strip():
            return []
        tokens = self.preprocessor.process(query)["filtered_tokens"]
        if not tokens:
            return []
        return self.ranker.rank(tokens)[:max(1, limit)]

    def crawl_and_index(self, start_url: str, max_pages: int = 5, max_depth: int = 1):
        queue = deque([(start_url, 0)])
        visited = set()
        session = requests.Session()
        session.headers.update({"User-Agent": "NovaSearchBot/1.0"})
        robots = RobotFileParser()
        robots_checked = set()
        base_domain = urlparse(start_url).netloc
        added = 0

        while queue and len(visited) < max_pages:
            url, depth = queue.popleft()
            url, _ = urldefrag(url)
            if url in visited or depth > max_depth:
                continue

            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or parsed.netloc != base_domain:
                continue

            domain = f"{parsed.scheme}://{parsed.netloc}"
            if domain not in robots_checked:
                robots.set_url(urljoin(domain, "/robots.txt"))
                try:
                    robots.read()
                except Exception:
                    pass
                robots_checked.add(domain)

            try:
                if robots.default_entry and not robots.can_fetch("NovaSearchBot", url):
                    continue
            except Exception:
                pass

            try:
                resp = session.get(url, timeout=10)
                resp.raise_for_status()
                if "text/html" not in resp.headers.get("Content-Type", "").lower():
                    continue

                visited.add(url)
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup.select("script, style, noscript, iframe, svg"):
                    tag.decompose()

                title = soup.title.get_text(" ", strip=True) if soup.title else url
                text = " ".join(soup.get_text(" ", strip=True).split())
                self.add_document(url=url, title=title, text=text)
                added += 1

                if depth < max_depth:
                    for a in soup.find_all("a", href=True):
                        next_url = urljoin(url, a["href"])
                        next_url, _ = urldefrag(next_url)
                        if next_url not in visited:
                            queue.append((next_url, depth + 1))

                time.sleep(0.3)
            except requests.RequestException:
                continue

        return {"crawled_pages": len(visited), "indexed_documents": added}