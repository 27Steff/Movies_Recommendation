import re

_ws_re = re.compile(r"\s+")
_punct_re = re.compile(r"[^\w\s]")

def normalize(text: str) -> str:
    if text is None:
        return ""
    t = text.lower()
    t = _punct_re.sub(" ", t)
    t = _ws_re.sub(" ", t).strip()
    return t
