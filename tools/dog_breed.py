import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from tools.http_client import get_http_session
import requests


DEFAULT_THEDOGAPI_BASE_URL = "https://api.thedogapi.com/v1"


@dataclass(frozen=True)
class DogBreedInfo:
    name: str
    temperament: Optional[str]
    origin: Optional[str]
    life_span: Optional[str]
    weight_metric: Optional[str]
    height_metric: Optional[str]


def _download_image(*, url: str, timeout_s: int = 15, max_bytes: int = 8 * 1024 * 1024) -> Tuple[bytes, str]:
    """
    Downloads image bytes with basic safety checks.
    Returns: (bytes, content_type)
    """
    headers = {"User-Agent": "VPg06Bot/1.0"}
    r = get_http_session().get(url, stream=True, timeout=timeout_s, headers=headers)
    r.raise_for_status()
    content_type = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if content_type and not content_type.startswith("image/"):
        raise ValueError(f"URL не выглядит как картинка (Content-Type={content_type})")

    buf = bytearray()
    for chunk in r.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ValueError("Картинка слишком большая (лимит 8MB)")
    if not buf:
        raise ValueError("Не удалось скачать картинку")
    return bytes(buf), (content_type or "application/octet-stream")


def _upload_to_thedogapi(*, image_bytes: bytes, filename: str, timeout_s: int = 20) -> Dict[str, Any]:
    api_key = os.getenv("THEDOGAPI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing env var: THEDOGAPI_API_KEY")

    base = os.getenv("THEDOGAPI_BASE_URL", DEFAULT_THEDOGAPI_BASE_URL).rstrip("/")
    url = f"{base}/images/upload"
    headers = {"x-api-key": api_key}
    files = {"file": (filename, image_bytes)}
    data = {"sub_id": "VPg06Bot"}  # Helps some accounts; harmless otherwise.
    r = get_http_session().post(url, headers=headers, files=files, data=data, timeout=timeout_s)
    r.raise_for_status()
    return r.json() or {}


def _fetch_image_details(*, image_id: str, timeout_s: int = 10) -> Dict[str, Any]:
    api_key = os.getenv("THEDOGAPI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing env var: THEDOGAPI_API_KEY")
    base = os.getenv("THEDOGAPI_BASE_URL", DEFAULT_THEDOGAPI_BASE_URL).rstrip("/")
    url = f"{base}/images/{image_id}"
    headers = {"x-api-key": api_key}
    r = get_http_session().get(url, headers=headers, timeout=timeout_s)
    r.raise_for_status()
    return r.json() or {}


def _parse_breed(breed: Dict[str, Any]) -> DogBreedInfo:
    weight = (breed.get("weight") or {}) if isinstance(breed.get("weight"), dict) else {}
    height = (breed.get("height") or {}) if isinstance(breed.get("height"), dict) else {}
    return DogBreedInfo(
        name=str(breed.get("name", "")).strip() or "Unknown",
        temperament=(str(breed.get("temperament", "")).strip() or None),
        origin=(str(breed.get("origin", "")).strip() or None),
        life_span=(str(breed.get("life_span", "")).strip() or None),
        weight_metric=(str(weight.get("metric", "")).strip() or None),
        height_metric=(str(height.get("metric", "")).strip() or None),
    )


def analyze_dog_from_image_url(*, image_url: str, timeout_s: int = 15) -> Dict[str, Any]:
    """
    Attempts to identify dog breed from an image URL using TheDogAPI.

    Returns a dict:
      - ok: bool
      - is_dog: bool
      - breed_name: str|None
      - caption_ru: str
    """
    image_url = (image_url or "").strip()
    if not image_url:
        raise ValueError("Пустой URL")

    image_bytes, content_type = _download_image(url=image_url, timeout_s=timeout_s)
    ext = "jpg"
    if content_type.endswith("png"):
        ext = "png"
    elif content_type.endswith("webp"):
        ext = "webp"
    filename = f"image.{ext}"

    try:
        upload = _upload_to_thedogapi(image_bytes=image_bytes, filename=filename)
    except requests.HTTPError as e:  # type: ignore[name-defined]
        # Some keys/plans disallow upload. Provide a friendly error.
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status == 403:
            return {
                "ok": False,
                "is_dog": False,
                "breed_name": None,
                "caption_ru": "TheDogAPI вернул 403 (доступ запрещён) при загрузке картинки. Проверь тариф/права API ключа.",
            }
        raise

    image_id = str(upload.get("id", "")).strip()
    breeds = upload.get("breeds") or []

    # Some TheDogAPI responses may not include breeds on upload; try fetching details.
    if (not breeds) and image_id:
        details = _fetch_image_details(image_id=image_id)
        breeds = details.get("breeds") or []

    if not breeds:
        return {
            "ok": True,
            "is_dog": False,
            "breed_name": None,
            "caption_ru": "Не смог определить породу собаки по этой картинке.",
        }

    top = breeds[0] or {}
    info = _parse_breed(top if isinstance(top, dict) else {})

    parts = [f"Порода: {info.name}"]
    if info.temperament:
        parts.append(f"Темперамент: {info.temperament}")
    if info.origin:
        parts.append(f"Происхождение: {info.origin}")
    if info.life_span:
        parts.append(f"Продолжительность жизни: {info.life_span}")
    if info.weight_metric:
        parts.append(f"Вес: {info.weight_metric} кг")
    if info.height_metric:
        parts.append(f"Рост: {info.height_metric} см")

    caption_ru = "\n".join(parts).strip()
    return {
        "ok": True,
        "is_dog": True,
        "breed_name": info.name,
        "caption_ru": caption_ru,
    }
