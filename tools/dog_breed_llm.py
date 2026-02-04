import json
import os
from typing import Any, Dict, Optional

from gptunnel_openai import get_openai_client, get_models
from tools.http_client import get_http_session
from loguru import logger


def _thedogapi_breed_search(*, breed_name: str, timeout_s: int = 15) -> Optional[Dict[str, Any]]:
    """
    Queries TheDogAPI breeds search by name.
    Endpoint: GET /v1/breeds/search?q=...
    """
    api_key = os.getenv("THEDOGAPI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing env var: THEDOGAPI_API_KEY")

    base = os.getenv("THEDOGAPI_BASE_URL", "https://api.thedogapi.com/v1").rstrip("/")
    url = f"{base}/breeds/search"
    headers = {"x-api-key": api_key}
    r = get_http_session().get(url, headers=headers, params={"q": breed_name}, timeout=timeout_s)
    r.raise_for_status()
    data = r.json() or []
    if not isinstance(data, list) or not data:
        return None
    top = data[0]
    return top if isinstance(top, dict) else None


def _llm_identify_dog_breed(*, image_url: str) -> str:
    """
    Uses a vision-capable chat model via GPTunnel to identify a dog breed from an image URL.
    Returns a short breed name in English suitable for TheDogAPI search, or 'NOT_DOG'.
    """
    openai_client = get_openai_client()
    chat_model, _ = get_models()

    system = (
        "You are a computer vision assistant.\n"
        "Task: identify the dog breed from the image.\n"
        "Return ONLY one of:\n"
        "- 'NOT_DOG' (if there is no dog or you are not confident)\n"
        "- a short dog breed name in English (e.g., 'Samoyed', 'German Shepherd').\n"
        "No punctuation, no extra words."
    )

    user_content = [
        {"type": "text", "text": "Identify the dog breed in this image."},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]

    resp = openai_client.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        temperature=0.1,
        max_tokens=30,
    )
    out = (resp.choices[0].message.content or "").strip()
    out = out.strip().strip('"').strip("'")
    return out or "NOT_DOG"


def _llm_compose_ru_caption(*, breed_name_en: str, breed_payload: Dict[str, Any]) -> str:
    """
    Turns TheDogAPI breed JSON into a concise Russian caption.
    """
    openai_client = get_openai_client()
    chat_model, _ = get_models()

    system = (
        "You write short Telegram captions in Russian.\n"
        "You are given a dog breed name (English) and TheDogAPI JSON fields.\n"
        "Write a concise caption in Russian, 3-7 lines, no markdown."
    )
    user = {
        "breed_name_en": breed_name_en,
        "thedogapi": breed_payload,
    }
    resp = openai_client.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ],
        temperature=0.2,
        max_tokens=250,
    )
    text = (resp.choices[0].message.content or "").strip()
    return text or f"Порода: {breed_name_en}"


def dog_photo_with_breed_fact(*, image_url: str) -> Dict[str, Any]:
    """
    Pipeline:
      1) LLM (vision) identifies breed from image URL.
      2) TheDogAPI provides factual fields about that breed.
      3) Return action for Telegram: photo_url + Russian caption.
    """
    logger.info("Dog pipeline: identify breed via LLM. url={!r}", image_url)
    breed = _llm_identify_dog_breed(image_url=image_url)
    if not breed or breed.upper() == "NOT_DOG":
        return {
            "type": "text",
            "text": "Не уверен, что на картинке собака или не смог определить породу.",
        }

    logger.info("Dog pipeline: breed={!r} -> fetch facts via TheDogAPI", breed)
    payload = _thedogapi_breed_search(breed_name=breed)
    if not payload:
        return {
            "type": "photo",
            "photo_url": image_url,
            "caption": f"Порода: {breed}\nНе нашёл факты о породе в TheDogAPI по этому названию.",
        }

    logger.info("Dog pipeline: compose RU caption via LLM. breed={!r}", breed)
    caption = _llm_compose_ru_caption(breed_name_en=breed, breed_payload=payload)
    return {"type": "photo", "photo_url": image_url, "caption": caption}
