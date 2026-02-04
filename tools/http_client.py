import os
from typing import Optional

import requests


_SESSION: Optional[requests.Session] = None


def get_http_session() -> requests.Session:
    """
    Shared requests session.

    By default we DO NOT trust environment proxy variables because a misconfigured proxy
    (e.g. pointing to 127.0.0.1:9) will break Telegram polling and all tool HTTP calls.

    If you need corporate proxies, set `REQUESTS_TRUST_ENV=1`.
    """
    global _SESSION
    if _SESSION is not None:
        return _SESSION

    s = requests.Session()
    trust_env = (os.getenv("REQUESTS_TRUST_ENV", "0").strip() == "1")
    s.trust_env = trust_env
    _SESSION = s
    return s

