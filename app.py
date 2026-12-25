from flask import Flask, render_template, request, redirect, url_for
from urllib.parse import urlparse
import ipaddress
import os
import socket

from crawler import fetch_page
from extractor import extract_content
from document_store import DocumentStore
from query_processor import process_query
from search_engine import search_documents

app = Flask(__name__)

# Initialize store safely (fallback if storage path is read-only/unavailable)
try:
    store = DocumentStore()
except Exception:
    app.logger.exception("DocumentStore initialization failed; falling back to empty store")
    store = None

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

            # 2. Search indexed documents
            processed = process_query(search)
            if isinstance(processed, dict) and processed.get("valid"):
                results = search_documents(processed, get_all_docs())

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
                or query in ((doc.get("content") or {}).get("text") or "").lower()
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