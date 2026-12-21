"""Open-Meteo client used by the weather MCP server.

Open-Meteo (https://open-meteo.com) is free and needs no API key.
Two endpoints are used:
  * geocoding-api.open-meteo.com  - turns a place name into coordinates
  * api.open-meteo.com/v1/forecast - current conditions + daily forecast
"""
from __future__ import annotations

from typing import Any

import httpx

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = httpx.Timeout(10.0, connect=5.0)
MAX_FORECAST_DAYS = 16

# WMO weather interpretation codes -> (description, emoji)
WMO_CODES: dict[int, tuple[str, str]] = {
    0: ("Clear sky", "☀️"),
    1: ("Mainly clear", "🌤️"),
    2: ("Partly cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Fog", "🌫️"),
    48: ("Depositing rime fog", "🌫️"),
    51: ("Light drizzle", "🌦️"),
    53: ("Moderate drizzle", "🌦️"),
    55: ("Dense drizzle", "🌧️"),
    56: ("Light freezing drizzle", "🌧️"),
    57: ("Dense freezing drizzle", "🌧️"),
    61: ("Slight rain", "🌦️"),
    63: ("Moderate rain", "🌧️"),
    65: ("Heavy rain", "🌧️"),
    66: ("Light freezing rain", "🌧️"),
    67: ("Heavy freezing rain", "🌧️"),
    71: ("Slight snowfall", "🌨️"),
    73: ("Moderate snowfall", "🌨️"),
    75: ("Heavy snowfall", "❄️"),
    77: ("Snow grains", "🌨️"),
    80: ("Slight rain showers", "🌦️"),
    81: ("Moderate rain showers", "🌧️"),
    82: ("Violent rain showers", "⛈️"),
    85: ("Slight snow showers", "🌨️"),
    86: ("Heavy snow showers", "❄️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm with slight hail", "⛈️"),
    99: ("Thunderstorm with heavy hail", "⛈️"),
}
RAIN_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
SNOW_CODES = {71, 73, 75, 77, 85, 86}

UNITS = {
    "celsius": {"temperature": "°C", "wind": "km/h", "precipitation": "mm"},
    "fahrenheit": {"temperature": "°F", "wind": "mph", "precipitation": "in"},
}


class WeatherError(Exception):
    """Any failure talking to Open-Meteo, with a user-friendly message."""


class LocationNotFoundError(WeatherError):
    pass


def describe(code: int | None) -> tuple[str, str]:
    if code is None:
        return ("Unknown", "❔")
    return WMO_CODES.get(int(code), ("Unknown", "❔"))


def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        resp = httpx.get(url, params=params, timeout=TIMEOUT)
    except httpx.TimeoutException as exc:
        raise WeatherError("Open-Meteo did not respond in time. Please try again.") from exc
    except httpx.HTTPError as exc:
        raise WeatherError(f"Could not reach Open-Meteo ({exc.__class__.__name__}).") from exc
    if resp.status_code != 200:
        reason = ""
        try:
            reason = resp.json().get("reason", "")
        except ValueError:
            pass
        raise WeatherError(f"Open-Meteo returned HTTP {resp.status_code}. {reason}".strip())
    return resp.json()


def search_locations(name: str, count: int = 5) -> list[dict[str, Any]]:
    """Return up to `count` places matching `name` (best match first)."""
    name = (name or "").strip()
    if len(name) < 2:
        raise LocationNotFoundError("Please give a location name with at least 2 characters.")
    data = _get_json(GEOCODE_URL, {"name": name, "count": count, "language": "en", "format": "json"})
    places = []
    for r in data.get("results") or []:
        places.append(
            {
                "name": r.get("name"),
                "admin1": r.get("admin1"),
                "country": r.get("country"),
                "country_code": r.get("country_code"),
                "latitude": r.get("latitude"),
                "longitude": r.get("longitude"),
                "timezone": r.get("timezone"),
                "population": r.get("population"),
            }
        )
    return places


def resolve_location(query: str) -> dict[str, Any]:
    """Resolve free text such as "Paris", "Paris, Texas" or "Springfield, US"."""
    parts = [p.strip() for p in (query or "").split(",") if p.strip()]
    if not parts:
        raise LocationNotFoundError("No location given.")
    city, qualifier = parts[0], " ".join(parts[1:]).lower()

    places = search_locations(city, count=10 if qualifier else 5)
    if not places and qualifier:
        # maybe the comma was part of the name
        places = search_locations(" ".join(parts), count=5)
    if not places:
        raise LocationNotFoundError(f"I couldn't find a place called “{query}”.")

    if qualifier:
        for p in places:
            fields = [p.get("country"), p.get("country_code"), p.get("admin1")]
            if any(f and (qualifier == f.lower() or qualifier in f.lower()) for f in fields):
                return p
    return places[0]


def display_name(place: dict[str, Any]) -> str:
    bits = [place.get("name")]
    if place.get("admin1") and place.get("admin1") != place.get("name"):
        bits.append(place["admin1"])
    if place.get("country"):
        bits.append(place["country"])
    return ", ".join(b for b in bits if b)


def get_weather(location: str, days: int = 7, units: str = "celsius") -> dict[str, Any]:
    """Current conditions and a daily forecast for a named location."""
    units = units if units in UNITS else "celsius"
    days = max(1, min(int(days), MAX_FORECAST_DAYS))
    place = resolve_location(location)

    params: dict[str, Any] = {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "timezone": "auto",
        "forecast_days": days,
        "current": ",".join(
            [
                "temperature_2m",
                "apparent_temperature",
                "relative_humidity_2m",
                "precipitation",
                "weather_code",
                "wind_speed_10m",
                "wind_direction_10m",
                "is_day",
            ]
        ),
        "daily": ",".join(
            [
                "weather_code",
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "precipitation_probability_max",
                "snowfall_sum",
                "wind_speed_10m_max",
                "sunrise",
                "sunset",
            ]
        ),
    }
    if units == "fahrenheit":
        params.update(temperature_unit="fahrenheit", wind_speed_unit="mph", precipitation_unit="inch")

    data = _get_json(FORECAST_URL, params)
    cur = data.get("current") or {}
    desc, icon = describe(cur.get("weather_code"))
    current = {
        "time": cur.get("time"),
        "temperature": cur.get("temperature_2m"),
        "feels_like": cur.get("apparent_temperature"),
        "humidity": cur.get("relative_humidity_2m"),
        "precipitation": cur.get("precipitation"),
        "wind_speed": cur.get("wind_speed_10m"),
        "wind_direction": cur.get("wind_direction_10m"),
        "weather_code": cur.get("weather_code"),
        "is_day": bool(cur.get("is_day", 1)),
        "description": desc,
        "icon": icon,
    }

    d = data.get("daily") or {}
    daily = []
    for i, date in enumerate(d.get("time") or []):
        def val(key: str):
            arr = d.get(key) or []
            return arr[i] if i < len(arr) else None

        code = val("weather_code")
        ddesc, dicon = describe(code)
        daily.append(
            {
                "date": date,
                "weather_code": code,
                "description": ddesc,
                "icon": dicon,
                "temp_max": val("temperature_2m_max"),
                "temp_min": val("temperature_2m_min"),
                "precipitation_sum": val("precipitation_sum"),
                "precipitation_probability": val("precipitation_probability_max"),
                "snowfall_sum": val("snowfall_sum"),
                "wind_speed_max": val("wind_speed_10m_max"),
                "sunrise": val("sunrise"),
                "sunset": val("sunset"),
                "is_rain": code in RAIN_CODES,
                "is_snow": code in SNOW_CODES,
            }
        )

    return {
        "location": {**place, "display_name": display_name(place)},
        "timezone": data.get("timezone"),
        "units": UNITS[units],
        "unit_system": units,
        "current": current,
        "daily": daily,
        "source": "Open-Meteo",
    }
