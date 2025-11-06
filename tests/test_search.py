import unittest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

class TestSearch(unittest.TestCase):
    def test_health(self):
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})

    def test_anchor_similar(self):
        r = client.post("/search", json={"query": "movies like Interstellar", "k": 3})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("results", data)
        # Interstellar should NOT appear when anchor is detected
        self.assertTrue(all("Interstellar" not in r["title"] for r in data["results"]))

    def test_keyword_fallback(self):
        r = client.post("/search", json={"query": "astronaut stranded", "k": 2})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("results", data)
        self.assertGreaterEqual(len(data["results"]), 1)

if __name__ == "__main__":
    unittest.main()