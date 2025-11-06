from typing import List, Dict, Tuple
import spacy
from spacy.matcher import PhraseMatcher

class Gazetteers:
    def __init__(self, nlp):
        self.nlp = nlp
        self.title_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        # future: person/org matchers too

    def build_titles(self, movies: List[Dict]):
        patterns = [self.nlp.make_doc(m["title"]) for m in movies if m.get("title")]
        self.title_matcher.add("TITLE", patterns)

    def match_titles(self, text: str) -> List[Tuple[str, Tuple[int,int]]]:
        doc = self.nlp(text or "")
        hits = []
        for _id, start, end in self.title_matcher(doc):
            span = doc[start:end]
            hits.append((span.text, (span.start_char, span.end_char)))
        return hits

# Singleton-ish loader
_NLP = None
_GAZ = None

def get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP

def get_gazetteers(movies: List[Dict]) -> Gazetteers:
    global _GAZ
    if _GAZ is None:
        nlp = get_nlp()
        _GAZ = Gazetteers(nlp)
        _GAZ.build_titles(movies)
    return _GAZ
