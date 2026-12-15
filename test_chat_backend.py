import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import AuthenticationError

import chat_backend


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.client = chat_backend.app.test_client()
        print('Done')

    def test_health_does_not_initialize_rag(self):
        with patch.object(chat_backend, "get_rag", side_effect=AssertionError("Unexpected initialization")):
            for path in ("/", "/health"):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["status"], "ok")

    def test_invalid_input(self):
        with patch.object(chat_backend, "get_rag") as get_rag:
            for payload in ({}, {"query": " "}, {"query": 4}, [], {"query": "x" * 10001}):
                self.assertEqual(self.client.post("/query", json=payload).status_code, 400)
            response = self.client.post("/query", data="{", content_type="application/json")
            self.assertEqual(response.status_code, 400)
            get_rag.assert_not_called()

    def test_form_and_json_queries(self):
        for options in ({"data": {"query": " lexical indexes "}}, {"json": {"query": " lexical indexes "}}):
            store, chain = Mock(), Mock()
            store.similarity_search.return_value = [SimpleNamespace(page_content="Indexed terms map to documents.")]
            chain.invoke.return_value = "An inverted index maps terms to documents."
            with patch.object(chat_backend, "get_rag", return_value=(store, chain)):
                response = self.client.post("/query", **options)
            self.assertEqual(response.status_code, 200)
            self.assertIn("maps terms", response.text)
            store.similarity_search.assert_called_once_with("lexical indexes", k=15)
            chain.invoke.assert_called_once_with({"context": "Indexed terms map to documents.", "question": "lexical indexes"})

    def test_empty_retrieval(self):
        store, chain = Mock(), Mock()
        store.similarity_search.return_value = []
        with patch.object(chat_backend, "get_rag", return_value=(store, chain)):
            response = self.client.post("/query", data={"query": "unknown"})
        self.assertEqual(response.text, "I don't know")
        chain.invoke.assert_not_called()

    def test_missing_key(self):
        chat_backend.get_rag.cache_clear()
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            response = self.client.post("/query", data={"query": "test"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("not configured", response.json["error"])

    def test_rejected_key(self):
        error = AuthenticationError("Invalid key", response=httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")), body=None)
        with patch.object(chat_backend, "get_rag", side_effect=error):
            response = self.client.post("/query", data={"query": "test"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("authentication failed", response.json["error"])


if __name__ == "__main__":
    unittest.main()
