import os
from typing import Optional


def get_openai_client():
    """
    OpenAI client configured for GPTunnel.
    Reads:
      - GPTUNNEL_API_KEY
      - GPTUNNEL_BASE_URL (default: https://gptunnel.ru/v1/)
    """
    from openai import OpenAI

    api_key = os.getenv("GPTUNNEL_API_KEY")
    if not api_key:
        raise RuntimeError("Missing env var: GPTUNNEL_API_KEY")

    base_url = os.getenv("GPTUNNEL_BASE_URL", "https://gptunnel.ru/v1/")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_models(
    *,
    chat_model_default: str = "o4-mini",
    embedding_model_default: str = "text-embedding-3-small",
) -> tuple[str, str]:
    chat_model: Optional[str] = os.getenv("CHAT_MODEL") or chat_model_default
    embedding_model: Optional[str] = os.getenv("EMBEDDING_MODEL") or embedding_model_default
    return chat_model, embedding_model

