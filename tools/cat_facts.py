import os

from tools.http_client import get_http_session


def get_cat_fact(*, timeout_s: int = 10) -> str:
    """
    Fetches one random cat fact.

    API: https://catfact.ninja/fact (no key).
    """
    base_url = os.getenv("CATFACT_API_BASE_URL", "https://catfact.ninja").rstrip("/")
    url = f"{base_url}/fact"
    r = get_http_session().get(url, timeout=timeout_s)
    r.raise_for_status()
    data = r.json() or {}
    fact = str(data.get("fact", "")).strip()
    if not fact:
        raise RuntimeError("Cat facts API returned empty fact")
    return fact
