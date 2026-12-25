from flask import Flask, jsonify, redirect, render_template, request, url_for
import ipaddress
import os
import re
import socket
from urllib.parse import urlparse

from crawler import fetch_page
from document_store import DocumentStore
from extractor import extract_content
from novasearch_engine import BM25Ranker, SearchIndexer, TextPreprocessor
from query_processor import process_query
from search_engine import search_documents

app = Flask(__name__)

# Initialize store safely (fallback if storage path is read-only/unavailable)
try:
    store = DocumentStore()
except Exception:
    app.logger.exception("DocumentStore initialization failed; falling back to empty store")
    store = None

preprocessor = TextPreprocessor()

# Supported website shortcuts
WEBSITES = {
    "google": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "facebook": "https://www.facebook.com",
    "github": "https://github.com",
    "wikipedia": "https://www.wikipedia.org",
}


def is_safe_url(url: str) -> bool:
    """Check whether a URL uses a public HTTP or HTTPS address."""
    try:
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False

        if not parsed.hostname or parsed.username or parsed.password:
            return False

        _ = parsed.port

        addresses = socket.getaddrinfo(
            parsed.hostname,
            None,
            type=socket.SOCK_STREAM,
        )

        if not addresses:
            return False

        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                return False

        return True

    except (ValueError, OSError):
        return False


def get_all_docs():
    if store is None:
        return []
    try:
        docs = store.get_all_documents()
        return docs if isinstance(docs, list) else []
    except Exception:
        app.logger.exception("Failed to read documents from store")
        return []


def count_unique_domains(docs):
    domains = {
        (urlparse(doc.get("url", "")).hostname or "").lower()
        for doc in docs
        if isinstance(doc, dict) and doc.get("url")
    }
    domains.discard("")
    return len(domains)


def _doc_text(doc: dict) -> str:
    content = doc.get("content")
    if isinstance(content, dict):
        text = content.get("text") or ""
    else:
        text = doc.get("text") or ""
    return str(text)


def _compute_hybrid_fields(query: str, doc: dict, bm25_score: float = 0.0) -> dict:
    q = (query or "").strip().lower()
    title = str(doc.get("title") or "")
    url = str(doc.get("url") or "")
    snippet = str(doc.get("snippet") or _doc_text(doc)[:220])

    title_l = title.lower()
    url_l = url.lower()
    snippet_l = snippet.lower()

    query_tokens = set(preprocessor.process(q)["filtered_tokens"])
    if not query_tokens and q:
        query_tokens = set(re.findall(r"[\w\u0900-\u097F]+", q, flags=re.UNICODE))

    doc_tokens = set(preprocessor.process(f"{title} {url} {snippet}")["filtered_tokens"])
    matched_tokens = sorted(query_tokens & doc_tokens)

    bonus = 0.0
    sources = []

    if bm25_score > 0:
        sources.append("BM25")

    if q and q in title_l:
        bonus += 15.0
        sources.append("Title")
    elif any(t in title_l for t in matched_tokens):
        bonus += 8.0
        sources.append("Title")

    if q and q in url_l:
        bonus += 8.0
        sources.append("URL")
    elif any(t in url_l for t in matched_tokens):
        bonus += 4.0
        sources.append("URL")

    if q and q in snippet_l:
        bonus += 4.0
        sources.append("Snippet")

    if matched_tokens:
        bonus += min(len(matched_tokens) * 2.0, 10.0)
        if "Lexical" not in sources:
            sources.append("Lexical")

    existing_score = doc.get("score")
    base_bm25 = float(bm25_score or doc.get("relevance_score") or 0.0)
    if base_bm25 == 0.0 and isinstance(existing_score, (int, float)):
        base_bm25 = float(existing_score)

    hybrid_score = round(base_bm25 + bonus, 4)
    match_source = " + ".join(sources) if sources else "Keyword"

    existing_terms = doc.get("matched_terms")
    if isinstance(existing_terms, (list, tuple)) and existing_terms:
        matched_terms = list(existing_terms)
    else:
        matched_terms = matched_tokens or ([q] if q else [])

    return {
        "snippet": (snippet + "..." if snippet and not snippet.endswith("...") and len(_doc_text(doc)) > 220 else snippet),
        "bm25_score": round(base_bm25, 4),
        "relevance_score": round(base_bm25, 4),
        "hybrid_score": hybrid_score,
        "score": hybrid_score,
        "match_source": match_source,
        "matched_terms": matched_terms,
    }


def bm25_search_fallback(query: str, docs: list, limit: int = 10) -> list:
    """Notebook BM25 ranker adapted to existing DocumentStore documents."""
    tokens = preprocessor.process(query)["filtered_tokens"]
    if not tokens or not docs:
        return []

    indexer = SearchIndexer()
    for idx, doc in enumerate(docs):
        if not isinstance(doc, dict):
            continue
        doc_id = str(doc.get("document_id") or doc.get("id") or f"doc_{idx}")
        title = str(doc.get("title") or "")
        url = str(doc.get("url") or "")
        text = _doc_text(doc)
        doc_tokens = preprocessor.process(f"{title} {text}")["filtered_tokens"]
        indexer.add_document({
            "id": doc_id,
            "document_id": doc_id,
            "title": title,
            "url": url,
            "text": text,
            "tokens": doc_tokens,
        })

    if indexer.total_documents == 0:
        return []

    ranker = BM25Ranker(indexer)
    ranked = ranker.rank(tokens)[: max(1, limit * 2)]

    doc_map = {
        str(d.get("document_id") or d.get("id")): d
        for d in docs
        if isinstance(d, dict)
    }

    formatted = []
    for item in ranked:
        original = doc_map.get(item["id"], {})
        merged = dict(original)
        merged.setdefault("document_id", item["id"])
        merged.setdefault("title", item["title"])
        merged.setdefault("url", item["url"])
        merged.update(_compute_hybrid_fields(query, merged, bm25_score=item["relevance_score"]))
        formatted.append(merged)

    formatted.sort(key=lambda d: d.get("hybrid_score", 0.0), reverse=True)
    return formatted[: max(1, limit)]


def run_hybrid_search(query: str, limit: int = 10):
    docs = get_all_docs()
    results = []

    processed = process_query(query)
    if isinstance(processed, dict) and processed.get("valid"):
        try:
            primary = search_documents(processed, docs)
            if isinstance(primary, list):
                results = primary
        except Exception:
            app.logger.exception("search_documents failed; falling back to BM25")

    if not results and docs:
        return bm25_search_fallback(query, docs, limit=limit)

    enriched = []
    for item in results:
        if not isinstance(item, dict):
            continue
        merged = dict(item)
        merged.update(_compute_hybrid_fields(query, merged, bm25_score=float(merged.get("relevance_score") or 0.0)))
        enriched.append(merged)

    enriched.sort(key=lambda d: d.get("hybrid_score", 0.0), reverse=True)
    return enriched[: max(1, limit)]


# Homepage and Search
@app.route("/", methods=["GET", "POST"])
def home():
    search = ""
    message = ""
    result = None
    results = []

    if request.method == "POST":
        search = request.form.get("search", "").strip()

        if not search:
            message = "Please enter something to search."
        else:
            website_name = search.lower()

            # 1. Search supported website shortcuts
            result = WEBSITES.get(website_name)

            # 2. Hybrid search (existing engine + BM25 fallback)
            results = run_hybrid_search(search, limit=10)

            # 3. Display appropriate message
            if result and results:
                message = (
                    f"Website found and {len(results)} "
                    "matching indexed page(s) found."
                )
            elif result:
                message = f"Website found: {search}"
            elif results:
                message = f"Found {len(results)} matching indexed page(s)."
            else:
                message = "No matching website or indexed documents found."

    return render_template(
        "index.html",
        search=search,
        message=message,
        result=result,
        results=results,
    )


# JSON API: Search (Render public URL integration)
@app.route("/api/search", methods=["GET"])
def api_search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"query": "", "count": 0, "results": []})

    try:
        limit = max(1, min(int(request.args.get("limit", 10)), 50))
    except ValueError:
        limit = 10

    raw_results = run_hybrid_search(q, limit=limit)
    safe_results = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        text = _doc_text(item)
        safe_results.append({
            "document_id": item.get("document_id") or item.get("id"),
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("snippet") or ((text[:220] + "...") if text else ""),
            "relevance_score": item.get("relevance_score"),
            "hybrid_score": item.get("hybrid_score"),
            "match_source": item.get("match_source"),
        })

    return jsonify({
        "query": q,
        "count": len(safe_results),
        "results": safe_results,
    })


# JSON API: Crawl & Index
@app.route("/api/index", methods=["POST"])
def api_index():
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()

    if not is_safe_url(url):
        return jsonify({"error": "Invalid or unsafe URL"}), 400
    if store is None:
        return jsonify({"error": "Document storage unavailable"}), 503

    html = fetch_page(url)
    if html is None:
        return jsonify({"error": "Crawling failed"}), 502

    try:
        extracted = extract_content(html, base_url=url)
        document = store.add_document(url, extracted)
        doc_id = (
            document.get("document_id", "N/A")
            if isinstance(document, dict)
            else getattr(document, "document_id", "N/A")
        )
        return jsonify({
            "status": "indexed",
            "document_id": doc_id,
            "url": url,
            "total_documents": len(get_all_docs()),
        })
    except Exception:
        app.logger.exception("API index failed for %s", url)
        return jsonify({"error": "Failed to process or store page"}), 500


# Crawler
@app.route("/crawl", methods=["GET", "POST"])
@app.route("/nova-crawler", methods=["GET", "POST"])
def crawl():
    message = ""
    message_type = "info"
    submitted_url = ""

    if request.method == "POST":
        submitted_url = request.form.get("url", "").strip()

        if not is_safe_url(submitted_url):
            message = (
                "Invalid or unsafe website URL. "
                "Use a public HTTP or HTTPS address."
            )
            message_type = "error"
        elif store is None:
            message = "Document storage is unavailable right now."
            message_type = "error"
        else:
            html = fetch_page(submitted_url)

            if html is None:
                message = (
                    "Crawling failed. The website may have "
                    "denied the request or did not respond."
                )
                message_type = "error"
            else:
                try:
                    extracted = extract_content(html, base_url=submitted_url)
                    document = store.add_document(submitted_url, extracted)

                    doc_id = (
                        document.get("document_id", "N/A")
                        if isinstance(document, dict)
                        else getattr(document, "document_id", "N/A")
                    )

                    message = (
                        "Website crawled and indexed successfully. "
                        f"Document ID: {doc_id}"
                    )
                    message_type = "success"

                except (ValueError, OSError, KeyError, TypeError):
                    app.logger.exception("Could not process or store crawled page")
                    message = (
                        "The webpage was fetched, but processing "
                        "or storage failed."
                    )
                    message_type = "error"

    all_documents = get_all_docs()

    return render_template(
        "crawl.html",
        message=message,
        message_type=message_type,
        submitted_url=submitted_url,
        document_count=len(all_documents),
        domain_count=count_unique_domains(all_documents),
        recent_documents=list(reversed(all_documents[-5:])),
    )


# Documents
@app.route("/documents")
def documents():
    message = request.args.get("message", "")
    query = request.args.get("q", "").strip().lower()
    all_documents = get_all_docs()

    if query:
        filtered_documents = [
            doc for doc in all_documents
            if isinstance(doc, dict) and (
                query in (doc.get("title") or "").lower()
                or query in (doc.get("url") or "").lower()
                or query in _doc_text(doc).lower()
            )
        ]
    else:
        filtered_documents = all_documents

    return render_template(
        "documents.html",
        documents=filtered_documents,
        total_documents=len(all_documents),
        unique_domains=count_unique_domains(all_documents),
        search_query=request.args.get("q", "").strip(),
        message=message,
    )


# Document Detail
@app.route("/document/<document_id>")
def document_detail(document_id):
    if store is None:
        return redirect(
            url_for("documents", message="Document storage is unavailable.")
        )

    try:
        doc = store.get_document(document_id)
    except Exception:
        app.logger.exception("Failed to read document %s", document_id)
        doc = None

    if not doc:
        return redirect(url_for("documents", message="Document not found!"))

    return render_template("document_detail.html", document=doc)


# Delete Document (PRG pattern)
@app.route("/delete/<document_id>", methods=["POST"])
def delete_document(document_id):
    if store is None:
        return redirect(
            url_for("documents", message="Document storage is unavailable.")
        )

    try:
        deleted = bool(store.delete_document(document_id))
    except Exception:
        app.logger.exception("Failed to delete document %s", document_id)
        deleted = False

    message = (
        "Document deleted successfully!"
        if deleted
        else "Document not found!"
    )

    return redirect(url_for("documents", message=message))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
