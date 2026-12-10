"""Mask client identifiers before text is sent to a model server that is not on this PC
(Kaggle through a tunnel, Groq, any remote vLLM), and put them back in the reply.

GSTIN 27ABCFS4821K1ZP  -> GSTIN_1     PAN ABCFS4821K -> PAN_1
phone / e-mail          -> PHONE_1 / EMAIL_1
The same value always gets the same placeholder inside one request, so the model can still
match "the GSTIN in the notice" with "the GSTIN in the reconciliation". Page images cannot be
masked: with REDACT_REMOTE=1, scanned notices still go to the server as images."""
import re
from urllib.parse import urlparse

PATTERNS = [
    ("GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")),
]


def is_remote(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host not in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "")


class Redactor:
    def __init__(self):
        self.forward: dict[str, str] = {}
        self.back: dict[str, str] = {}

    def mask(self, text: str) -> str:
        if not text:
            return text
        for label, pat in PATTERNS:
            def repl(m, label=label):
                value = m.group(0)
                if value not in self.forward:
                    n = sum(1 for k in self.back if k.startswith(label + "_")) + 1
                    token = f"{label}_{n}"
                    self.forward[value] = token
                    self.back[token] = value
                return self.forward[value]
            text = pat.sub(repl, text)
        return text

    def unmask(self, text: str) -> str:
        if not text or not self.back:
            return text
        # longest tokens first so GSTIN_12 is not partly replaced by GSTIN_1
        for token in sorted(self.back, key=len, reverse=True):
            text = re.sub(rf"\b{re.escape(token)}\b", self.back[token], text)
        return text
