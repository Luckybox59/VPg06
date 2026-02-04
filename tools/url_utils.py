import re
from typing import Optional
from urllib.parse import urlparse


_URL_RE = re.compile(r"(https?://[^\s<>\"]+)", re.IGNORECASE)


def extract_first_url(text: str) -> Optional[str]:
    """
    Extracts the first URL from text and strips common trailing punctuation.
    This is intentionally simple and safe for Telegram messages.
    """
    if not text:
        return None
    m = _URL_RE.search(text)
    if not m:
        return None
    url = m.group(1).strip()
    url = url.rstrip(").,;:!?'\"”’]")
    return url or None


def is_probably_image_url(url: str) -> bool:
    """
    Cheap, offline check: looks at the URL path extension.
    """
    try:
        p = urlparse(url)
        path = (p.path or "").lower()
        for ext in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"):
            if path.endswith(ext):
                return True
    except Exception:
        pass
    return False
