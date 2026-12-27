"""What is going on right now for the channel's viewers (US, UK, Canada, Australia), for the episode writer:
today's date and season, public holidays and family occasions in the next two weeks, today's fun days, the weather
in one big city of each country, today's trending searches, and small daily sparks (a dad joke, a dog fact, a
kid-friendly activity). Everything is free and keyless (sources picked from github.com/public-apis/public-apis); a
source that does not answer is simply left out."""
import datetime
import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

COUNTRIES = {"US": "the US", "GB": "the UK", "CA": "Canada", "AU": "Australia"}
# family occasions that are not public holidays (month, day)
OCCASIONS = {(2, 14): "Valentine's Day", (3, 17): "St. Patrick's Day", (4, 1): "April Fools' Day",
             (10, 31): "Halloween", (12, 24): "Christmas Eve", (12, 31): "New Year's Eve"}
TRENDS_RSS = "https://trends.google.com/trending/rss?geo={}"
FUN_DAYS_RSS = "https://www.daysoftheyear.com/feed/"      # today's fun days ("National Cookie Exchange Day")
CITIES = [("New York", "the US", 40.71, -74.01), ("London", "the UK", 51.51, -0.13), ("Toronto", "Canada", 43.65, -79.38),
          ("Sydney", "Australia", -33.87, 151.21)]
OPEN_METEO = ("https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&current=temperature_2m,weather_code"
              "&daily=weather_code,temperature_2m_max,snowfall_sum&forecast_days=3&timezone=auto")
WTTR = "https://wttr.in/{}?format=j1"      # second weather source when Open-Meteo refuses
WMO = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "cloudy", 45: "foggy", 48: "foggy", 51: "drizzle",
       53: "drizzle", 55: "drizzle", 56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
       65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow",
       77: "snow grains", 80: "showers", 81: "showers", 82: "heavy showers", 85: "snow showers", 86: "snow showers",
       95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail"}
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


def season(today):
    north = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer",
             7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}[today.month]
    south = {"winter": "summer", "summer": "winter", "spring": "autumn", "autumn": "spring"}[north]
    return north, south


def upcoming(today, days=14):
    found = {}
    try:
        import holidays
        for code, name in COUNTRIES.items():
            cal = holidays.country_holidays(code, years=[today.year, today.year + 1])
            for d, what in cal.items():
                if today <= d <= today + datetime.timedelta(days=days):
                    found.setdefault((d, re.sub(r"\s*\(observed\)", "", what)), set()).add(name)
    except Exception:  # noqa: BLE001
        pass
    for k in range(days + 1):
        d = today + datetime.timedelta(days=k)
        if (d.month, d.day) in OCCASIONS:
            found.setdefault((d, OCCASIONS[(d.month, d.day)]), set()).add("everywhere")
    return [(d, what, sorted(where)) for (d, what), where in sorted(found.items())]


def trending(limit=12):
    out = {}
    for code, name in COUNTRIES.items():
        try:
            req = urllib.request.Request(TRENDS_RSS.format(code), headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                root = ET.fromstring(r.read())
            titles = [i.findtext("title") for i in root.iter("item")]
            out[name] = [t for t in titles if t][:limit]
        except Exception:  # noqa: BLE001
            continue
    return out


def fun_days():
    try:
        req = urllib.request.Request(FUN_DAYS_RSS, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            root = ET.fromstring(r.read())
        names = [html.unescape(i.findtext("title") or "") for i in root.iter("item")]
        return [re.sub(r"^Today is\s+", "", n).strip() for n in names if n.strip()][:8]
    except Exception:  # noqa: BLE001
        return []


def fetch(url, accept="application/json"):
    req = urllib.request.Request(url, headers={"User-Agent": "lulu-shorts (https://github.com/Mizainsa/lulu-shorts)",
                                               "Accept": accept})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def weather():
    """One line per country: today and the next two days in its big city (Open-Meteo, then wttr.in)."""
    out = []
    try:
        data = json.loads(fetch(OPEN_METEO.format(",".join(str(c[2]) for c in CITIES),
                                                  ",".join(str(c[3]) for c in CITIES))))
        for (city, country, _, _), d in zip(CITIES, data):
            days = d["daily"]
            parts = [f"{WMO.get(code, 'mixed')} {round(t)}°C" + (f", {sn:g} cm snow" if sn else "")
                     for code, t, sn in zip(days["weather_code"], days["temperature_2m_max"], days["snowfall_sum"])]
            out.append(f"{city} ({country}): today {parts[0]}; tomorrow {parts[1]}; then {parts[2]}")
        return out
    except Exception:  # noqa: BLE001
        out = []
    for city, country, _, _ in CITIES:
        try:
            d = json.loads(fetch(WTTR.format(urllib.parse.quote(city))))
            parts = []
            for w in d["weather"][:3]:
                h = w["hourly"][len(w["hourly"]) // 2]
                snow = sum(float(x.get("chanceofsnow", 0)) for x in w["hourly"]) / max(1, len(w["hourly"]))
                parts.append(f"{h['weatherDesc'][0]['value'].strip().lower()} {w['maxtempC']}°C" +
                             (", snow likely" if snow >= 40 else ""))
            out.append(f"{city} ({country}): today {parts[0]}; tomorrow {parts[1]}; then {parts[2]}")
        except Exception:  # noqa: BLE001
            continue
    return out


UNSAFE = re.compile(r"\b(drugs?|explosives?|bombs?|guns?|kill\w*|die[sd]?|death|dead|blood|alcohol|beer|wine|sex\w*|"
                    r"weapons?|cancer|poison\w*)\b", re.I)


def sparks():
    """Small daily sparks for jokes: a dad joke (icanhazdadjoke), a dog fact (dogapi.dog) and a kid-friendly
    activity (Bored API)."""
    out = {}
    try:
        out["dad joke"] = json.loads(fetch("https://icanhazdadjoke.com/"))["joke"].strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        out["dog fact"] = json.loads(fetch("https://dogapi.dog/api/v2/facts?limit=1"))["data"][0]["attributes"][
            "body"].strip()
    except Exception:  # noqa: BLE001
        pass
    for _ in range(4):
        try:
            a = json.loads(fetch("https://bored-api.appbrewery.com/random"))
            if a.get("kidFriendly"):
                out["family activity"] = a["activity"].strip()
                break
        except Exception:  # noqa: BLE001
            break
    return {k: v for k, v in out.items() if not UNSAFE.search(v)}


# what parents type into YouTube search right now (YouTube's own autocomplete, US): real, relatable toddler moments
PARENT_SEEDS = ["when your toddler", "toddler won't", "my toddler keeps", "toddler funny", "when your kid",
                "toddler tries", "mom life", "dad life", "toddler vs", "toddler first time", "toddler refuses",
                "toddler obsessed with"]
NOT_FUNNY = re.compile(r"\b(hit\w*|bit(e|ing)|throw(ing)? up|vomit\w*|sick|fever|hell|damn|pregnan\w*|codes?|"
                       r"diagnos\w*|autis\w*|speech delay|hospital|cry(ing)? all|seizure\w*|choke\w*|scream\w* at)\b",
                       re.I)


def parent_searches(today=None, seeds=4):
    """Today's real YouTube searches by parents, from a rotating set of seeds (a few requests a day)."""
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    k = today.toordinal()
    picks = [PARENT_SEEDS[(k * seeds + i) % len(PARENT_SEEDS)] for i in range(seeds)]
    found = []
    for q in picks:
        try:
            raw = fetch("https://suggestqueries.google.com/complete/search?client=firefox&ds=yt&gl=US&hl=en&q=" +
                        urllib.parse.quote(q))
            for s in json.loads(raw.decode("utf-8", "ignore"))[1]:
                s = s.strip()
                if s != q and s not in found and not NOT_FUNNY.search(s) and not UNSAFE.search(s):
                    found.append(s)
        except Exception:  # noqa: BLE001
            continue
    return found[:14]


def build(today=None):
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    north, south = season(today)
    lines = [f"Today is {today:%A %d %B %Y}. It is {north} in the US, UK and Canada and {south} in Australia."]
    soon = upcoming(today)
    if soon:
        lines.append("Coming up: " + "; ".join(
            f"{what} on {d:%a %d %b} ({days_word((d - today).days)}; {', '.join(where)})"
            for d, what, where in soon))
    fun = fun_days()
    if fun:
        lines.append("Today's fun days: " + ", ".join(fun))
    sky = weather()
    if sky:
        lines.append("Weather where the viewers live: " + " | ".join(sky))
    trends = trending()
    for name, titles in trends.items():
        lines.append(f"Trending searches today in {name}: " + ", ".join(titles))
    asks = parent_searches(today)
    if asks:
        lines.append("What parents are searching on YouTube right now (real searches; each is a relatable moment you "
                     "MAY build the episode on): " + "; ".join(asks))
    spark = sparks()
    if spark:
        lines.append("Small sparks you MAY use (only if they fit naturally): " +
                     "; ".join(f"{k}: \"{v}\"" for k, v in spark.items()))
    return "\n".join(lines), {"soon": [(str(d), w) for d, w, _ in soon], "fun": fun, "weather": sky,
                              "trends": trends, "parents": asks, "sparks": spark}


def days_word(n):
    return "today" if n == 0 else ("tomorrow" if n == 1 else f"in {n} days")


if __name__ == "__main__":
    text, _ = build()
    print(text)
