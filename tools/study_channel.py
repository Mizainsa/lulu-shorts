"""Study a YouTube channel: what it posts, how often, what works, and how its videos open.

usage: python tools/study_channel.py <channel url> <out folder> [--hooks N]

Writes to <out folder>:
  videos.json      every long video and Short with views and length (yt-dlp, flat list)
  report.md        counts, cadence, length, view spread, the title formulas that repeat, the best and weakest videos,
                   and the opening ~75 seconds (the hook) of the newest and best videos, from YouTube's own captions
  thumbs.jpg       the thumbnails of the best videos side by side
Free and keyless: yt-dlp + YouTube's public captions and thumbnails. YouTube sometimes asks cloud machines to sign in
("not a bot"); a video that is refused is skipped and named in the report.
"""
import collections
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

from PIL import Image


def ytdlp(*args, timeout=180):
    r = subprocess.run(["yt-dlp", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def flat(url):
    code, out, err = ytdlp("--flat-playlist", "-J", url)
    if code != 0 or not out.strip():
        return []
    return (json.loads(out) or {}).get("entries") or []


def details(vid):
    code, out, err = ytdlp("-j", "--skip-download", f"https://www.youtube.com/watch?v={vid}", timeout=120)
    return json.loads(out) if code == 0 and out.strip() else None


def hook(meta, seconds=75):
    caps = (meta.get("subtitles") or {}).get("en") or (meta.get("automatic_captions") or {}).get("en") or []
    url = next((c["url"] for c in caps if c.get("ext") == "json3"), None)
    if not url:
        return ""
    data = json.loads(urllib.request.urlopen(url, timeout=60).read())
    parts = []
    for ev in data.get("events", []):
        if ev.get("tStartMs", 0) / 1000 > seconds:
            break
        parts.append("".join(s.get("utf8", "") for s in ev.get("segs") or []))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def formula(title):
    """The shape of a title with its subject words taken out, so repeated formulas group together."""
    t = re.sub(r"[’']", "'", title.lower())
    keep = {"why", "do", "does", "don't", "doesn't", "can't", "won't", "we", "they", "it", "them", "so", "taste", "tastes",
            "like", "eat", "if", "but", "not", "never", "how", "what", "is", "are", "the", "a", "still", "everywhere",
            "every", "day", "humans", "isn't", "didn't", "can", "be", "a", "pet", "more", "than", "really"}
    words = [w if w in keep else "_" for w in re.findall(r"[a-z']+|\.", t)]
    return re.sub(r"(_ )+_", "_", " ".join(words))


def main(url, out, hooks=4):
    os.makedirs(out, exist_ok=True)
    base = url.rstrip("/")
    longs, shorts = flat(base + "/videos"), flat(base + "/shorts")
    json.dump({"videos": longs, "shorts": shorts}, open(os.path.join(out, "videos.json"), "w"), indent=1)
    lines = [f"# {base}", "", f"- long videos: {len(longs)}; Shorts: {len(shorts)}"]
    for name, items in (("long videos", longs), ("Shorts", shorts)):
        if not items:
            continue
        views = [e.get("view_count") or 0 for e in items]
        mins = [(e.get("duration") or 0) / 60 for e in items]
        lines += [f"- {name}: {sum(views):,} views in all, median {statistics.median(views):,.0f}, "
                  f"top {max(views):,}; length median {statistics.median(mins):.1f} min"]
    every = longs or shorts
    groups = collections.Counter(formula(e["title"]) for e in every)
    lines += ["", "## Title formulas that repeat"]
    for f, n in groups.most_common(8):
        if n > 1:
            avg = statistics.mean((e.get("view_count") or 0) for e in every if formula(e["title"]) == f)
            lines.append(f"- {n} x `{f}` (average {avg:,.0f} views)")
    ranked = sorted(every, key=lambda e: -(e.get("view_count") or 0))
    lines += ["", "## Best 10"] + [f"- {e.get('view_count') or 0:,} | {e['title']}" for e in ranked[:10]]
    lines += ["", "## Weakest 5"] + [f"- {e.get('view_count') or 0:,} | {e['title']}" for e in ranked[-5:]]
    # dates and hooks of the newest, the oldest and the best videos
    picks = [every[0], every[-1]] + [e for e in ranked if e not in (every[0], every[-1])][:max(0, hooks - 2)]
    lines += ["", "## How they open (first ~75 s)"]
    refused = []
    for e in picks:
        meta = details(e["id"])
        time.sleep(3)
        if not meta:
            refused.append(e["title"])
            continue
        try:
            text = hook(meta)
        except Exception:  # noqa: BLE001
            text = ""
        lines += [f"### {meta['title']}", f"{meta.get('upload_date')} · {meta.get('view_count'):,} views · "
                  f"{meta.get('like_count')} likes · {meta.get('comment_count')} comments · "
                  f"{meta.get('channel_follower_count')} subscribers now", "", text[:1200] or "(no captions)", ""]
    if refused:
        lines += ["YouTube refused (sign-in check): " + "; ".join(refused)]
    thumbs = []
    for e in ranked[:6]:
        try:
            data = urllib.request.urlopen(f"https://i.ytimg.com/vi/{e['id']}/hqdefault.jpg", timeout=30).read()
            p = os.path.join(out, f"t_{e['id']}.jpg")
            open(p, "wb").write(data)
            thumbs.append(Image.open(p).convert("RGB").resize((480, 360)))
        except Exception:  # noqa: BLE001
            pass
    if thumbs:
        sheet = Image.new("RGB", (480 * 3, 360 * ((len(thumbs) + 2) // 3)), "white")
        for i, im in enumerate(thumbs):
            sheet.paste(im, ((i % 3) * 480, (i // 3) * 360))
        sheet.save(os.path.join(out, "thumbs.jpg"), quality=85)
    open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--hooks") + 1]) if "--hooks" in sys.argv else 4
    main(sys.argv[1], sys.argv[2], n)
