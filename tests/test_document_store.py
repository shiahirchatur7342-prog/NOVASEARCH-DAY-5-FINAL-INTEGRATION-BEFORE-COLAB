import json
import tempfile
import unittest
from pathlib import Path

from document_store import DocumentStore


class DocumentStoreTests(unittest.TestCase):

    def test_crud_and_extended_document_schema(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = DocumentStore(Path(temp_dir) / "documents.json")

            source = {
                "title": "Test title",
                "headings": ["Heading"],
                "paragraphs": ["Paragraph"],
                "links": ["https://example.com/more"],
            }

            doc = store.add_document("https://example.com", source)
            doc_id = doc["document_id"]

            self.assertEqual(doc["url"], "https://example.com/")
            self.assertEqual(doc["content"]["text"], "Heading Paragraph")
            self.assertEqual(doc["content"]["links"], ["https://example.com/more"])
            self.assertTrue(doc["fetched_at"])
            self.assertEqual(store.get_document(doc_id)["title"], "Test title")

            self.assertTrue(store.update_document(doc_id, {"title": "Updated title"}))
            self.assertEqual(store.get_document(doc_id)["title"], "Updated title")
            self.assertEqual(len(store.get_all_documents()), 1)

            self.assertTrue(store.delete_document(doc_id))
            self.assertIsNone(store.get_document(doc_id))
            self.assertFalse(store.delete_document("missing-id"))

    def test_duplicate_url_updates_existing_document(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = DocumentStore(Path(temp_dir) / "documents.json")

            first = store.add_document(
                "https://example.com/",
                {
                    "title": "First Version",
                    "headings": [],
                    "paragraphs": ["Old content"]
                }
            )

            second = store.add_document(
                "https://EXAMPLE.com/#section",
                {
                    "title": "Updated Version",
                    "headings": [],
                    "paragraphs": ["New content"]
                }
            )

            self.assertEqual(first["document_id"], second["document_id"])
            self.assertEqual(len(store.get_all_documents()), 1)
            self.assertEqual(
                store.get_document(first["document_id"])["title"],
                "Updated Version"
            )

    def test_empty_url_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = DocumentStore(Path(temp_dir) / "documents.json")

            with self.assertRaises(ValueError):
                store.add_document("", {})

    def test_invalid_extracted_content_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = DocumentStore(Path(temp_dir) / "documents.json")

            with self.assertRaises(ValueError):
                store.add_document("https://example.com", "invalid")

    def test_invalid_content_field_types_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = DocumentStore(Path(temp_dir) / "documents.json")

            with self.assertRaises(ValueError):
                store.add_document(
                    "https://example.com",
                    {
                        "headings": "Not a list",
                        "paragraphs": [],
                        "links": []
                    }
                )

    def test_update_missing_document_returns_false(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = DocumentStore(Path(temp_dir) / "documents.json")

            self.assertFalse(
                store.update_document("missing-id", {"title": "New title"})
            )

    def test_invalid_json_database_raises_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "documents.json"
            store = DocumentStore(file_path)

            file_path.write_text("{invalid json", encoding="utf-8")

            with self.assertRaises(ValueError):
                store.get_all_documents()


if __name__ == "__main__":
    unittest.main()