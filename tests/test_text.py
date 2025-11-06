import unittest
from app.text import normalize

class TestNormalize(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(normalize(" Movies like Interstellar!!!  "), "movies like interstellar")
    def test_none(self):
        self.assertEqual(normalize(None), "")
    def test_punct_and_spaces(self):
        self.assertEqual(normalize("A,B..C   D"), "a b c d")

if __name__ == "__main__":
    unittest.main()