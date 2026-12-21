"""Rule-based natural-language query parser (no LLM, no API key).

Splits a message into clauses, classifies each clause as weather / news,
and extracts slots: locations, day/time range, weather focus (rain, snow…)
and news topic. Follow-up handling (inheriting context) is done by the
orchestrator; this module only reports what the text itself says.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ------------------------------------------------------------------ vocab
STRONG_WEATHER = {
    "weather", "temperature", "temp", "forecast", "rain", "raining", "rainy", "snow", "snowing",
    "snowy", "sunny", "cloudy", "clouds", "windy", "humid", "humidity", "storm", "stormy",
    "thunderstorm", "umbrella", "degrees", "celsius", "fahrenheit", "fog", "foggy", "drizzle",
    "precipitation", "freezing", "showers", "hail", "sunshine", "wind",
}
WEAK_WEATHER = {"hot", "cold", "warm", "chilly", "sun", "jacket", "coat", "outside"}
NEWS_WORDS = {
    "news", "headline", "headlines", "article", "articles", "stories", "story", "happening",
    "breaking", "updates", "update", "press", "reports", "journalism", "going on",
}
GREETINGS = {"hi", "hello", "hey", "hiya", "yo", "good morning", "good evening", "good afternoon"}
THANKS = {"thanks", "thank you", "thx", "cheers", "great", "ok", "okay", "cool", "nice", "awesome"}
HELP_RE = re.compile(r"\b(help|what can you do|how do(es)? (this|it) work|what do you do)\b")

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# words that are never part of a location / topic
FILLER = {
    "what", "what's", "whats", "how", "how's", "hows", "is", "are", "was", "will", "would", "be",
    "it", "its", "it's", "the", "a", "an", "like", "going", "to", "do", "does", "did", "i", "me",
    "my", "we", "you", "should", "need", "can", "could", "tell", "show", "give", "get", "find",
    "please", "current", "currently", "now", "right", "today", "tonight", "tomorrow", "this",
    "next", "week", "weekend", "days", "day", "morning", "afternoon", "evening", "there", "here",
    "and", "also", "about", "in", "for", "at", "on", "of", "with", "near", "around", "by", "outside",
    "any", "some", "latest", "recent", "top", "breaking", "today's", "todays", "current",
    "there's", "theres", "after", "be", "gonna", "bring", "wear", "take", "expected", "expect",
    "much", "many", "chance", "chances", "probability", "or", "else", "more", "other", "then",
    "up", "anything", "something", "know", "want", "see", "check", "look", "report", "conditions",
    "condition", "hey", "hi", "hello", "ok", "okay", "so", "well", "um", "please", "pls", "thanks",
    "compare", "versus", "vs", "between", "same", "time", "moment", "the", "outlook", "detailed",
    "first", "last", "over", "weekly", "daily", "hourly", "week's", "few", "couple",
}
# fillers for news topics must keep weather-ish words ("cold war", "hot dogs")
TOPIC_FILLER = FILLER | NEWS_WORDS
FILLER = FILLER | STRONG_WEATHER | WEAK_WEATHER | NEWS_WORDS | set(WEEKDAYS) | {d + "s" for d in WEEKDAYS}

LOCATION_PREPS = r"in|for|at|near|around|of|about|to"
_STOP_LOCATION = re.compile(
    r"\b(?:today|tonight|tomorrow|now|right now|currently|this|next|on|at|for|like|during|over|"
    r"in the|in \d+|by|after|before|with|please|then|and the|and what|and how|"
    + "|".join(WEEKDAYS)
    + r")\b|[?!.;]",
    re.I,
)
_CLAUSE_SPLIT = re.compile(r"\s*(?:\b(?:and also|and then|as well as|and|also|plus)\b|;|\?\s+(?=\w))\s*", re.I)


# ------------------------------------------------------------------ data
@dataclass
class WeatherSlots:
    locations: list[str] = field(default_factory=list)
    uses_there: bool = False          # "there", "same place"
    when: str | None = None           # "now" | "day" | "range"
    day_offset: int | None = None     # for when == "day"
    weekday: int | None = None        # 0=Mon … for when == "day"
    range_days: int | None = None     # for when == "range"
    weekend: bool = False
    focus: str | None = None          # "rain" | "snow" | "temperature" | "wind" | "sun" | None

    def describe_when(self) -> str:
        if self.when == "range":
            return "this weekend" if self.weekend else f"next {self.range_days} days"
        if self.when == "day":
            if self.weekday is not None:
                return WEEKDAYS[self.weekday].capitalize()
            return {0: "today", 1: "tomorrow", 2: "the day after tomorrow"}.get(
                self.day_offset or 0, f"in {self.day_offset} days"
            )
        return "now"


@dataclass
class NewsSlots:
    topic: str | None = None
    more: bool = False


@dataclass
class ParsedQuery:
    text: str
    intents: list[str] = field(default_factory=list)  # ordered: "weather", "news"
    weather: WeatherSlots | None = None
    news: NewsSlots | None = None
    special: str | None = None  # "greeting" | "thanks" | "help" | "more"
    has_time_expression: bool = False

    @property
    def intent_label(self) -> str:
        if self.special and not self.intents:
            return self.special
        if not self.intents:
            return "unknown"
        return "both" if len(self.intents) > 1 else self.intents[0]


# ------------------------------------------------------------------ helpers
def _norm(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z'\-\.]*", text.lower())


def classify(text: str) -> set[str]:
    low = text.lower()
    words = set(w.strip(".'") for w in _words(low))
    intents = set()
    has_news = bool(words & NEWS_WORDS) or "going on" in low or "what's new" in low
    if words & STRONG_WEATHER or (words & WEAK_WEATHER and not has_news):
        intents.add("weather")
    if re.search(r"\bwill it (be )?(rain|snow|sun|storm)", low) or re.search(r"\bhow (hot|cold|warm)\b", low):
        intents.add("weather")
    if has_news:
        intents.add("news")
    return intents


def split_clauses(text: str) -> list[tuple[str, set[str]]]:
    """Split into clauses and group neighbours so that clauses with no intent
    stick to the previous one ("weather in Paris and London")."""
    parts = [p for p in _CLAUSE_SPLIT.split(text) if p and p.strip()]
    groups: list[tuple[str, set[str]]] = []
    for part in parts:
        intents = classify(part)
        if groups and (not intents or intents == groups[-1][1]):
            prev_text, prev_int = groups[-1]
            groups[-1] = (f"{prev_text} and {part}", prev_int or intents)
        else:
            groups.append((part, intents))
    return groups


def parse_time(text: str, slots: WeatherSlots) -> bool:
    low = text.lower()
    found = True
    if re.search(r"\bday after tomorrow\b", low):
        slots.when, slots.day_offset = "day", 2
    elif re.search(r"\btomorrow\b", low):
        slots.when, slots.day_offset = "day", 1
    elif m := re.search(r"\bin (\d{1,2}) days?\b", low):
        slots.when, slots.day_offset = "day", int(m.group(1))
    elif m := re.search(r"\b(?:next|coming|following|for|over) (?:the )?(?:next )?(\d{1,2}) days\b|\b(\d{1,2})[- ]day\b", low):
        slots.when, slots.range_days = "range", int(m.group(1) or m.group(2))
    elif re.search(r"\bweekend\b", low):
        slots.when, slots.weekend = "range", True
    elif re.search(r"\b(this|next|the) week\b|\bweekly\b|\bweek'?s\b", low):
        slots.when, slots.range_days = "range", 7
    elif any(re.search(rf"\b{d}s?\b", low) for d in WEEKDAYS):
        idx = next(i for i, d in enumerate(WEEKDAYS) if re.search(rf"\b{d}s?\b", low))
        slots.when, slots.weekday = "day", idx
    elif re.search(r"\b(today|tonight|this (morning|afternoon|evening))\b", low):
        slots.when, slots.day_offset = "day", 0
    elif re.search(r"\b(now|right now|currently|at the moment|outside)\b", low):
        slots.when = "now"
    else:
        found = False
    if not found and re.search(r"\bforecast\b", low):
        slots.when, slots.range_days = "range", 7
        found = True
    return found


def parse_focus(text: str) -> str | None:
    low = text.lower()
    if re.search(r"\b(snow\w*|blizzard|sleet)\b", low):
        return "snow"
    if re.search(r"\b(rain\w*|umbrella|drizzle|showers?|precipitation|wet|storm\w*|thunder\w*)\b", low):
        return "rain"
    if re.search(r"\b(wind\w*|breez\w*|gust\w*)\b", low):
        return "wind"
    if re.search(r"\b(sunny|sunshine|clear sk\w*)\b", low):
        return "sun"
    if re.search(r"\b(hot|cold|warm|chilly|temperature|temp|degrees|jacket|coat)\b", low):
        return "temperature"
    return None


def _clean_phrase(phrase: str, filler: set[str] | None = None) -> str:
    filler = FILLER if filler is None else filler
    phrase = phrase.strip(" ,.?!'\"-")
    tokens = phrase.split()
    while tokens and tokens[0].lower().strip(",.?!") in filler:
        tokens.pop(0)
    while tokens and tokens[-1].lower().strip(",.?!") in filler:
        tokens.pop()
    return " ".join(tokens).strip(" ,.?!")


def _title(loc: str) -> str:
    return " ".join(w if any(c.isupper() for c in w) else w.capitalize() for w in loc.split())


def extract_locations(text: str, preps: str = LOCATION_PREPS, allow_bare: bool = True) -> tuple[list[str], bool]:
    """Return (locations, uses_there)."""
    low = text.lower()
    uses_there = bool(re.search(r"\b(there|same (place|city)|that (place|city))\b", low))
    # drop durations so "for 20 days in Paris" does not become a place name
    text = re.sub(r"\b(?:for|over|in|next)?\s*(?:the )?(?:next )?\d{1,2}[- ]?days?\b", " ", text, flags=re.I)
    candidate = None

    for m in re.finditer(rf"\b(?:{preps})\s+(.+)", text, re.I):
        rest = m.group(1)
        # cut at the first time word / preposition / punctuation (keep commas: "Paris, France")
        stop = _STOP_LOCATION.search(rest)
        chunk = rest[: stop.start()] if stop else rest
        chunk = _clean_phrase(chunk)
        if chunk and not all(w.lower() in FILLER for w in chunk.replace(",", " ").split()):
            candidate = chunk
            break

    if candidate is None and allow_bare:
        # no preposition: "london weather tomorrow", "weather berlin"
        tokens = re.findall(r"[A-Za-z][A-Za-z'\-\.]*|,", text)
        runs, cur = [], []
        for tok in tokens:
            if tok == "," and cur:
                cur.append(",")
            elif tok.lower() in FILLER or tok == ",":
                if cur:
                    runs.append(cur)
                cur = []
            else:
                cur.append(tok)
        if cur:
            runs.append(cur)
        runs = [" ".join(r).replace(" ,", ",").strip(", ") for r in runs]
        runs = [r for r in runs if len(r) >= 2]
        if runs:
            candidate = max(runs, key=len)

    if not candidate:
        return [], uses_there
    # several cities: "Paris and London", "Paris vs Tokyo", "Paris & Rome"
    pieces = re.split(r"\s+(?:and|vs\.?|versus|or|&)\s+", candidate, flags=re.I)
    locs = [_title(_clean_phrase(p)) for p in pieces]
    return [l for l in locs if l], uses_there


def extract_topic(text: str) -> str | None:
    low = _norm(text)
    patterns = [
        r"\b(?:news|headlines?|articles?|stories|story|updates?|reports?)\s+(?:about|on|regarding|concerning|related to|for|from|in|of|with|around)\s+(?P<t>.+)",
        r"\b(?:what'?s|what is)\s+(?:happening|going on|new)\s+(?:in|with|at|around)\s+(?P<t>.+)",
        r"\b(?:latest|anything|update)\s+(?:on|about)\s+(?P<t>.+)",
        r"\babout\s+(?P<t>.+)",
        r"^(?P<t>.+?)\s+(?:news|headlines|updates)\b",
    ]
    for pat in patterns:
        m = re.search(pat, low, re.I)
        if not m:
            continue
        t = m.group("t")
        t = re.split(r"[?!;]|\b(?:today|right now|this week|please|lately|recently)\b", t, flags=re.I)[0]
        t = _clean_phrase(t, TOPIC_FILLER)
        if t and not all(w.lower() in TOPIC_FILLER for w in t.split()):
            return t
    return None


# ------------------------------------------------------------------ main entry
def parse(message: str) -> ParsedQuery:
    text = _norm(message)
    low = text.lower().strip(" ?!.")
    pq = ParsedQuery(text=text)

    if not text:
        pq.special = "empty"
        return pq
    if low in GREETINGS or re.fullmatch(r"(hi|hello|hey)( there)?[!,. ]*\w{0,12}", low):
        pq.special = "greeting"
        return pq
    if low in THANKS or re.fullmatch(r"(thanks|thank you)( (very|so) much)?( a lot)?[!. ]*", low):
        pq.special = "thanks"
        return pq
    if HELP_RE.search(low):
        pq.special = "help"
        return pq
    if re.fullmatch(r"(show |tell me |give me |load )?(me )?(some )?more( news| headlines| articles| please)*", low):
        pq.special = "more"
        return pq

    weather_texts, news_texts = [], []
    for clause, intents in split_clauses(text):
        if "weather" in intents and "news" in intents:
            weather_texts.append(clause)
            news_texts.append(clause)
        elif "weather" in intents:
            weather_texts.append(clause)
        elif "news" in intents:
            news_texts.append(clause)

    # order of intents as they appear in the message
    order = []
    for clause, intents in split_clauses(text):
        for i in ("weather", "news"):
            if i in intents and i not in order:
                order.append(i)
    pq.intents = order

    ws = WeatherSlots()
    pq.has_time_expression = parse_time(text, ws)
    if "weather" in pq.intents:
        wtext = " and ".join(weather_texts)
        ws.locations, ws.uses_there = extract_locations(wtext)
        if not ws.locations and not ws.uses_there:
            # "What's the weather and news in London?" - location sits in another clause
            ws.locations, _ = extract_locations(text, preps="in|for|at|near|around", allow_bare=False)
        ws.focus = parse_focus(wtext)
        pq.weather = ws
    if "news" in pq.intents:
        ntext = " and ".join(news_texts)
        more = bool(re.search(r"\bmore\b", ntext.lower()))
        pq.news = NewsSlots(topic=extract_topic(ntext), more=more)
    if not pq.intents:
        # keep slots so the orchestrator can use them for follow-ups
        ws.locations, ws.uses_there = extract_locations(text)
        ws.focus = parse_focus(text)
        pq.weather = ws
        pq.news = NewsSlots(topic=extract_topic(text))
    return pq
