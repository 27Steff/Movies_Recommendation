from typing import List, Dict
import spacy

_NLP = None
# Useful labels:
# - WORK_OF_ART: often catches movie titles
# - PERSON: actors/directors
# - ORG, GPE, NORP: studios/places/groups
# - DATE: "90s", "2015", "recent"
KEEP = {"WORK_OF_ART", "PERSON", "ORG", "GPE", "NORP", "DATE"}

def _nlp():
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError as e:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' not installed. "
                "Run: python -m spacy download en_core_web_sm"
            ) from e
    return _NLP

def extract_entities(text: str) -> List[Dict[str, str]]:
    doc = _nlp()(text or "")
    ents = []
    for ent in doc.ents:
        if ent.label_ in KEEP:
            ents.append({"text": ent.text, "label": ent.label_})
    return ents
