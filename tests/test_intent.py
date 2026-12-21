"""Offline tests for the rule-based intent parser.  Run: python -m pytest -q"""
import pytest

from agents.intent import parse


@pytest.mark.parametrize(
    "query, intent, locations, when, focus, topic",
    [
        ("What's the weather in London?", "weather", ["London"], None, None, None),
        ("Will it rain tomorrow in New York?", "weather", ["New York"], "day", "rain", None),
        ("london weather tomorrow", "weather", ["London"], "day", None, None),
        ("Compare weather in Tokyo and Seoul", "weather", ["Tokyo", "Seoul"], None, None, None),
        ("forecast for Paris, Texas", "weather", ["Paris, Texas"], "range", None, None),
        ("Is it going to be cold in Oslo this weekend", "weather", ["Oslo"], "range", "temperature", None),
        ("Do I need an umbrella in Amsterdam today?", "weather", ["Amsterdam"], "day", "rain", None),
        ("What are the latest headlines?", "news", None, None, None, None),
        ("News about artificial intelligence", "news", None, None, None, "artificial intelligence"),
        ("latest tech news", "news", None, None, None, "tech"),
        ("news on the cold war", "news", None, None, None, "cold war"),
        ("What's the weather in Paris and the latest news about AI?", "both", ["Paris"], None, None, "AI"),
        ("What's the weather and news in London?", "both", ["London"], None, None, "London"),
    ],
)
def test_parse(query, intent, locations, when, focus, topic):
    pq = parse(query)
    assert pq.intent_label == intent
    if locations is not None:
        assert pq.weather.locations == locations
        assert pq.weather.when == when
        assert pq.weather.focus == focus
    if intent in ("news", "both"):
        assert pq.news.topic == topic


def test_follow_up_has_no_intent_but_keeps_slots():
    pq = parse("What about Friday?")
    assert pq.intents == [] and pq.has_time_expression and pq.weather.weekday == 4
    pq = parse("And in Madrid?")
    assert pq.intents == [] and pq.weather.locations == ["Madrid"]


def test_there_and_specials():
    assert parse("Will it snow there on Friday?").weather.uses_there
    assert parse("hi").special == "greeting"
    assert parse("help").special == "help"
    assert parse("more").special == "more"
    assert parse("thanks!").special == "thanks"


def test_duration_is_not_a_location():
    pq = parse("what's the forecast for 20 days in Paris")
    assert pq.weather.locations == ["Paris"] and pq.weather.range_days == 20
