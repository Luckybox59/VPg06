import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from tools.http_client import get_http_session


@dataclass(frozen=True)
class GeoResult:
    name: str
    country: str
    latitude: float
    longitude: float
    timezone: Optional[str]


def _geocode_open_meteo(*, location: str, timeout_s: int = 10) -> GeoResult:
    base = os.getenv("OPEN_METEO_GEOCODING_BASE_URL", "https://geocoding-api.open-meteo.com/v1").rstrip("/")
    url = f"{base}/search"
    params = {
        "name": location,
        "count": 1,
        "language": "ru",
        "format": "json",
    }
    r = get_http_session().get(url, params=params, timeout=timeout_s)
    r.raise_for_status()
    data = r.json() or {}
    results = data.get("results") or []
    if not results:
        raise ValueError(f"Не смог найти локацию: {location}")
    top = results[0] or {}
    return GeoResult(
        name=str(top.get("name", "")).strip() or location,
        country=str(top.get("country", "")).strip() or "",
        latitude=float(top["latitude"]),
        longitude=float(top["longitude"]),
        timezone=(str(top.get("timezone", "")).strip() or None),
    )


def _forecast_open_meteo(*, lat: float, lon: float, timezone: Optional[str], timeout_s: int = 10) -> Dict[str, Any]:
    base = os.getenv("OPEN_METEO_BASE_URL", "https://api.open-meteo.com/v1").rstrip("/")
    url = f"{base}/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min",
        "timezone": timezone or "auto",
    }
    r = get_http_session().get(url, params=params, timeout=timeout_s)
    r.raise_for_status()
    return r.json() or {}


def _pick_today_range(daily: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    try:
        tmin = daily.get("temperature_2m_min") or []
        tmax = daily.get("temperature_2m_max") or []
        mn = float(tmin[0]) if len(tmin) > 0 and tmin[0] is not None else None
        mx = float(tmax[0]) if len(tmax) > 0 and tmax[0] is not None else None
        return mn, mx
    except Exception:
        return None, None


def get_weather(*, location: str, timeout_s: int = 10) -> str:
    """
    Returns a concise weather summary for a location query.

    APIs: Open-Meteo Geocoding + Forecast (no key).
    """
    location = (location or "").strip()
    if not location:
        raise ValueError("Пустой запрос локации")

    geo = _geocode_open_meteo(location=location, timeout_s=timeout_s)
    data = _forecast_open_meteo(lat=geo.latitude, lon=geo.longitude, timezone=geo.timezone, timeout_s=timeout_s)

    current = (data.get("current") or {}) if isinstance(data, dict) else {}
    daily = (data.get("daily") or {}) if isinstance(data, dict) else {}

    temp = current.get("temperature_2m", None)
    wind = current.get("wind_speed_10m", None)
    tmin, tmax = _pick_today_range(daily if isinstance(daily, dict) else {})

    place = geo.name + (f", {geo.country}" if geo.country else "")

    parts = [f"Погода: {place}"]
    if temp is not None:
        parts.append(f"Сейчас: {temp}°C")
    if wind is not None:
        parts.append(f"Ветер: {wind} м/с")
    if (tmin is not None) or (tmax is not None):
        if tmin is None:
            parts.append(f"Сегодня: до {tmax}°C")
        elif tmax is None:
            parts.append(f"Сегодня: от {tmin}°C")
        else:
            parts.append(f"Сегодня: {tmin}…{tmax}°C")

    return " | ".join(parts)
