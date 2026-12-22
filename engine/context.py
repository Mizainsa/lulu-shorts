"""What is going on right now for the channel's viewers (US, UK, Canada, Australia), for the episode writer:
today's date and season, public holidays and family occasions in the next two weeks, and today's trending searches.
Everything is free and keyless; a source that does not answer is simply left out."""
import datetime
import html
import re
import urllib.request
import xml.etree.ElementTree as ET

COUNTRIES = {"US": "the US", "GB": "the UK", "CA": "Canada", "AU": "Australia"}
# family occasions that are not public holidays (month, day)
OCCASIONS = {(2, 14): "Valentine's Day", (3, 17): "St. Patrick's Day", (4, 1): "April Fools' Day",
             (10, 31): "Halloween", (12, 24): "Christmas Eve", (12, 31): "New Year's Eve"}
TRENDS_RSS = "https://trends.google.com/trending/rss?geo={}"
FUN_DAYS_RSS = "https://www.daysoftheyear.com/feed/"      # today's fun days ("National Cookie Exchange Day")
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
    trends = trending()
    for name, titles in trends.items():
        lines.append(f"Trending searches today in {name}: " + ", ".join(titles))
    return "\n".join(lines), {"soon": [(str(d), w) for d, w, _ in soon], "fun": fun, "trends": trends}


def days_word(n):
    return "today" if n == 0 else ("tomorrow" if n == 1 else f"in {n} days")


if __name__ == "__main__":
    text, _ = build()
    print(text)
