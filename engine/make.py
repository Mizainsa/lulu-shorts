"""The Lulu's Little Mischief (@LuluLittleMischief) engine. Runs on GitHub (.github/workflows/lulu.yml): the
channel's own free Gemini key (writing and voices) and the owner's Kaggle GPU (pictures and motion).

    python engine/make.py tick    every hour: finish the episode Kaggle has made, or start the day's episode
    python engine/make.py start   start an episode now (for the first days or a manual extra one)
    python engine/make.py art     channel art (profile pictures and one-line banners), to choose by eye

An episode: Gemini writes it (6 scenes, one of six series, never repeating earlier episodes), a blind viewer checks it is understood, and it leaves the GPU job
in pending.json on the public state branch -> the owner's GPU helper (Mizainsa/yt-auto, tools/lulu_gpu.py, hourly)
runs it on Kaggle with engine/kernel_*.py, twice: first three candidate stills per scene (Z-Image-Turbo), from which
Gemini picks the best and writes the motion for what is really in it; then Wan2.2-I2V moves the chosen stills -> the helper puts
the pictures and clips on its public branch lulu-gpu -> the next hourly run here downloads them, Gemini TTS speaks
the lines and ffmpeg builds the Short: only the clean part of each clip, a little faster, 32 fps, voices, big word captions. Nothing is
lost while Kaggle is busy: the episode waits in pending.json until its pictures and clips are there.
Files: LULU_STATE (state branch: history.json, pending.json), LULU_OUT (out branch: short.mp4, meta.json,
sheet.jpg), ART_OUT (art mode).
"""
import datetime, hashlib, io, json, os, random, re, shutil, subprocess, sys, time, traceback, urllib.error, urllib.request, uuid, wave

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cast import CAPTION_COLOURS, LOOKS, SERIES, STYLE, VOICE_FALLBACK, VOICES  # noqa: E402
from common import gemini_json, log, say  # noqa: E402
import context  # noqa: E402

STATE = os.environ.get("LULU_STATE", "lulu_state")
OUT = os.environ.get("LULU_OUT", "lulu_out")
ART_OUT = os.environ.get("ART_OUT", "art_out")
WORK = os.path.join(OUT, "work")
GPU_RAW = "https://raw.githubusercontent.com/Mizainsa/yt-auto/lulu-gpu/"   # the owner's GPU helper hands results here
# the channel's own public numbers, served by its uploader (engine/uploader.gs doGet, deployment "stats")
STATS_URL = ("https://script.google.com/macros/s/AKfycbyXu63S2e81ehIrEFDhd79cdC0XVrdfNT2o63ZxRvGzYUX0R8kPhFTCSOEGoDZw6jWLUQ"
             "/exec")
IMG_W, IMG_H = 720, 1248       # the 480x832 shape of the motion model, drawn larger
FPS = 32
FONT_NAME = "Luckiest Guy"
SCENES = 6
DAILY = int(os.environ.get("LULU_DAILY", "1"))        # episodes a day (free Kaggle GPU: 30 hours a week)
START_HOUR = int(os.environ.get("LULU_START_HOUR", "15"))   # UTC hour the day's episode starts (18:00 Riyadh)
CLIP_S = 81 / 16                # one animated shot: 81 frames at 16 fps
MIN_SCENE_S = 1.9              # the shortest shot on screen
LEAD, GAP, TAIL = 0.08, 0.12, 0.17     # silence before, between and after the lines of a shot (seconds)
VOICE_SPEED = 1.08             # every line a touch livelier
MOTION_SPEED = 1.35            # clips play up to this much faster: the motion model moves slowly
CANDIDATES = 3                 # pictures drawn per scene; a vision agent picks the best one before it is animated
GIVE_UP_HOURS = 30             # an episode whose GPU work has not come back by then is dropped
SHORT_NAMES = {"LULU": "the little toddler girl", "MAX": "the boy", "MOM": "the mother", "DAD": "the father",
               "GRANDMA": "the grandmother", "BISCUIT": "the puppy", "BEEP": "the little white robot"}
TOKENS = r"\{(" + "|".join(LOOKS) + r")\}"


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def sh(cmd, timeout=3600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-800:]}")
    return r.stdout


def load(name, default):
    p = os.path.join(STATE, name)
    return json.load(open(p)) if os.path.exists(p) else default


def store(name, data):
    os.makedirs(STATE, exist_ok=True)
    p = os.path.join(STATE, name)
    if data is None:
        if os.path.exists(p):
            os.remove(p)
        return
    json.dump(data, open(p, "w"), indent=1, ensure_ascii=False)


def report(**kw):
    os.makedirs(OUT, exist_ok=True)
    kw["at"] = now().isoformat()
    json.dump(kw, open(os.path.join(OUT, "report.json"), "w"), indent=1, ensure_ascii=False)
    log("report: " + json.dumps(kw, ensure_ascii=False)[:600])


# ------------------------------------------------------------------ the episode
WRITER = """You write ONE episode of the YouTube Shorts channel "Lulu's Little Mischief": 3D Pixar-style animated \
shorts about Lulu, a cute 3-year-old toddler girl whose innocent mischief drives her loving family crazy.
Audience: parents aged 25-45 in the US, UK, Canada and Australia, who laugh because they have lived it. The tone is \
warm, funny, relatable and wholesome: never mean, never gross, no danger to the child (no knives, fire, stoves, \
medicine, electricity, deep water, choking items, heights, cars), no brands, no real people, no scary moments.

The family (write them in the image and motion text ONLY as these tokens, exactly, with the braces):
{LULU} = Lulu, 3, the star. She talks like a toddler: 1-4 words a line ("Uh-oh!", "Lulu did it!", "Mine!", "Is \
cake!").
{MAX} = Max, 8, her big brother.
{MOM} = Mom.  {DAD} = Dad.  {GRANDMA} = Grandma.  {BISCUIT} = Biscuit, the family's puppy (he never talks).
{BEEP} = Beep, the family's little home robot (speaker "beep"); he obeys Lulu too literally. Mostly in the series \
"Lulu & the Robot", only now and then elsewhere.

This episode's series: "SERIES_NAME" — SERIES_ABOUT
This is episode EPISODE_NO of the series.
Earlier episodes of the channel (do NOT repeat their situation or joke): EARLIER

What the channel's own numbers say so far: LESSONS

What is going on for the viewers right now (use it so the episode feels like today):
TIMELY
- If Christmas, New Year or another big family holiday is 4 days away or less, make this episode a holiday special \
of its series (decorations, presents, cookies for Santa, holiday dinner, countdown, party hats).
- The real weather where the viewers live may set the scene (a rainy day stuck indoors, a snow day, a hot \
Australian Christmas) when it helps the joke. Dad may tell one groan-worthy dad joke if it fits.
- Otherwise you may build the situation on ONE real parents' search from the list (they are what parents live \
right now), on ONE of today's fun days (a cookie day, a pajama day...) or borrow ONE of \
today's trending topics, only if it is family-safe and fits a toddler's home naturally (a gadget, the weather, a \
popular game or dance, AI and robots). Never news tragedies, crime, politics, real people, sports results or brands.

THE_PITCH

How a Short is built:
- Exactly 6 scenes. Each scene becomes ONE animated shot of up to 5 seconds made from a single still picture. Each \
shot shows ONE clear, visible action done with the whole body or the face (runs in, jumps up, throws up both arms, \
spins, peeks out from behind the sofa, slides across the floor, claps, drops the jaw, hugs, tiptoes away). Never tiny \
hand work with small objects close to the camera (hands and fingers break in animation). At most 2 characters in a \
picture (3 only if the story truly needs it), each one shown exactly once, faces clearly visible, medium or wide shot.
- The story is a clear chain of cause and effect in ONE place: every scene is caused by the scene before it. A \
stranger reading only the six captions in order must understand who wanted what, what went wrong and why the ending \
is funny. The grown-ups' and Max's lines carry the story in natural full sentences; Lulu says 1 to 5 cute, clear \
words. No cryptic lines that only make sense to the writer.
- Every episode must be its own story: a fresh setup, a different twist and a different outcome from the earlier \
episodes (not "Lulu breaks something, Mom gasps" again). Vary who discovers what, where it happens and how it ends \
(Lulu wins, Max gets blamed, Dad joins in, Grandma covers for her, the robot "helps"...). The jokes land for \
PARENTS (their tired, loving point of view), not for small children.
- Tell it strictly in the order it happens: NO flashbacks, never open on the ending. Scene 1 is the hook AND the \
set-up: something is already going on, and a grown-up, Max or the narrator says in one plain sentence what the \
situation is ("Grandma's lemon punch is super sour. Lulu wants some."). Scene 2: what Lulu wants or does. Scenes 3-4: \
it goes wrong, then worse. Scene 5: someone finds out or falls for it. Scene 6 is the punchline: the funniest picture \
together with its clearest funny line, so parents replay and comment.
- One simple idea only: one want, one object, one twist. If the story turns on an object (a cup, a box, a remote), it \
is big, easy to recognise, described with the same words and visible in every picture where it matters, and the line \
spoken there names it.
- Dialogue: short, natural, spoken American English. Each scene has 1 or 2 lines and at most 14 words in total, \
so it is spoken in under 4 seconds. Speakers: lulu, max, mom, dad, grandma, beep, narrator. The narrator may speak at \
most twice in the episode (best in scene 1, to set up the story); the family does most of the talking. Lines must be easy for a voice actor: no stage \
directions inside the text, no emojis, no sound words except simple ones like "Uh-oh!" or "Whoa!".
- Only write what a simple picture model can draw: people standing, sitting, running, hugging, pointing, holding or \
wearing ONE ordinary object. It cannot draw faces or tongues touching glass, licking, reflections, mirrors, windows as \
the main thing, smears, stains or drips, body parts on their own, a picture inside a picture, extreme close-ups, or \
tricky contact between people and things. A joke that needs one of these is the wrong joke.
- "place": the ONE place of the episode in 12-25 words (room or location, 3 fixed details, light). It is put into \
every picture word for word, so all six shots happen there.
- "image": the still picture, 35-60 words: the place (keep ONE home location style for the whole episode and repeat its key \
details in every scene so it looks the same), who is where, their expressions, the action frozen mid-moment, the \
camera (eye level, medium or medium-close shot), warm light. Use the tokens for the people. No text, signs or \
screens with writing in the picture.
- "motion": one sentence with strong verbs: the visible action in this shot (what the body does and how the face \
changes) and a simple camera move (a slow push-in, or a short pan following the action), using the tokens. The action \
must be big enough to see clearly, at normal speed.
- "title": a catchy YouTube title of 4-7 words (20-45 characters), curiosity and humor, one emoji at the end, no \
hashtags.
- "description": two short sentences about the moment plus one question that invites parents to comment.
- "tags": 8-12 search tags (lowercase).
- "comment": the channel's own first comment under the Short: one short, warm question that makes parents answer \
with their own story (at most 20 words, one emoji).

Return ONLY this JSON:
{"title": "...", "description": "...", "tags": ["..."], "comment": "...",
 "idea": "<one sentence: the situation and the twist>", "place": "...",
 "scenes": [{"image": "...", "motion": "...", "lines": [{"who": "mom", "text": "..."}]}]}"""


# ------------------------------------------------------------------ the writers' room (four agents)
ROOM_BRIEF = WRITER.split("How a Short is built:")[0].replace("You write ONE episode", "You work on ONE episode")

PITCHER = ROOM_BRIEF.replace("THE_PITCH", "") + """Your job: pitch 5 DIFFERENT episode ideas for this series. Each must \
work as six 5-second shots in ONE place with a clear cause-and-effect story that a stranger understands from the \
captions alone, is told in the order it happens (no flashback), escalate, and end on a twist parents want to replay and share. Make them clearly different from each other and from the earlier episodes.

Return ONLY this JSON:
{"pitches": [{"idea": "<the situation in one sentence>", "hook": "<the opening shot>",
              "twist": "<the ending>", "why_parents_laugh": "<the relatable truth behind it>"}]}"""

SHOWRUNNER = ROOM_BRIEF.replace("THE_PITCH", "") + """You are the showrunner. Here are the pitches for this \
episode:
PITCHES

Pick the ONE that will do best as a YouTube Short for parents: the strongest first-second hook, the most \
relatable truth, a real twist, clearly new compared with the earlier episodes, easy to show in six simple shots \
with at most 3 characters each, and family-safe. Then give the writer 3 short, concrete notes to make it funnier.

Return ONLY this JSON: {"pick": <number of the pitch, 1-5>, "notes": ["...", "...", "..."]}"""

DOCTOR = """You are the script doctor of the YouTube Shorts channel "Lulu's Little Mischief" (3D animated family \
comedy about Lulu, a 3-year-old, for parents in the US, UK, Canada and Australia). Here is the writer's episode as \
JSON:
EPISODE

Check it and fix what is weak, keeping the same story and the same JSON shape:
- Scene 1 must hook in the first second and say plainly what the situation is. The story runs in the order it \
happens: remove any flashback or opening on the ending.
- Every line must sound like real people talking; Lulu speaks 1-4 toddler words; each scene has 1-2 lines and at \
most 14 words in total; the narrator speaks at most twice.
- The last scene must land a clear twist or punchline that makes parents replay, laugh and comment; when it fits, \
end on a picture that flows naturally back into scene 1, so the Short loops.
- Every "image" must use the character tokens exactly as given ({LULU}, {MAX}, {MOM}, {DAD}, {GRANDMA}, {BISCUIT}, \
{BEEP}), keep one home location style in every scene, show at most 2 characters, and contain no text, signs or \
writing; every "motion" is one big, clearly visible body or face action at normal speed with a simple camera move; \
no tiny hand work with small objects close to the camera; at most 2 characters per picture (3 only if needed), each \
character exactly once (no twins, no duplicates).
- Story logic: read the six captions alone, in order. A stranger must understand who wanted what, what went wrong \
and why the end is funny. Every scene must follow from the one before and happen in the same place as scene 1. \
Rewrite cryptic or disconnected lines; let Mom, Dad, Max or Grandma say the clear sentence and keep Lulu's lines \
short and cute.
- Every "image" stays 35-60 words and repeats the same description of the place and of the important object.
- The picture model draws only simple staging: rewrite any scene that needs licking, faces or tongues on glass, \
mirrors, reflections, smears, stains, loose body parts, pictures inside pictures or extreme close-ups.
- Nothing unsafe for a child, no brands, no real people, nothing scary or mean.
- Title of 4-7 words with one emoji; description of two short sentences plus a question; 8-12 lowercase tags; one \
warm first comment question.

Return ONLY the full, corrected episode JSON (same keys: title, description, tags, comment, idea, place, scenes)."""


def _need_pitches(d):
    if not isinstance(d, dict) or len(d.get("pitches") or []) < 3:
        raise ValueError("too few pitches")


def _need_pick(n):
    def check(d):
        if not isinstance(d, dict) or not str(d.get("pick", "")).isdigit() or not 1 <= int(d["pick"]) <= n:
            raise ValueError("bad pick")
    return check


VIEWER = """You are a parent scrolling YouTube Shorts with no information about this one. You see six quick shots, about \
3 seconds each. For each shot, here is what is on screen and what is said:
SHOTS

Be a strict, distracted viewer. First retell the story in two sentences. Then score 1-10:
clear = you understood at once who wanted what, what went wrong and why the ending is funny (any flashback, missing \
link, unnamed thing or cryptic line costs points); funny = you would smile and watch it again.
List every exact point that confused you and how to fix it.

Return ONLY this JSON: {"story": "...", "clear": 1-10, "funny": 1-10, "problems": ["..."]}"""


def _need_scores(d):
    if not isinstance(d, dict):
        raise ValueError("no scores")
    float(d["clear"]), float(d["funny"])


def blind_viewer(ep, notes):
    """A viewer who knows nothing watches the script; what confused them is rewritten, at most twice.
    Returns (episode, score); the score is clear * 2 + funny."""
    best, best_score = ep, -1.0
    for turn in range(3):
        shots = "\n".join(f"{k + 1}. ON SCREEN: {named(sc['image'])} | MOVES: {named(sc['motion'])} | SAID: " +
                          " / ".join(f"{ln['who']}: {named(ln['text'])}" for ln in sc["lines"])
                          for k, sc in enumerate(ep["scenes"]))
        try:
            v = gemini_json(VIEWER.replace("SHOTS", shots), 0.2, _need_scores, tag="blind viewer")
            score = float(v["clear"]) * 2 + float(v["funny"])
            log(f"blind viewer: clear {v['clear']}, funny {v['funny']}: {v.get('problems')}")
            notes.setdefault("viewer", []).append([v["clear"], v["funny"]])
            if score > best_score:
                best, best_score = ep, score
            if (float(v["clear"]) >= 9 and float(v["funny"]) >= 7) or turn == 2:
                break
            ep = gemini_json(DOCTOR.replace("EPISODE", json.dumps(ep, ensure_ascii=False)) +
                             "\n\nA first-time viewer retold it as: " + str(v.get("story")) +
                             "\nand was confused by these points; fix every one, simplify the story if needed:\n- " +
                             "\n- ".join(map(str, v.get("problems") or ["make it clearer and funnier"])),
                             0.6, validate_episode, tag="rewrite")
        except Exception as e:  # noqa: BLE001
            log(f"blind viewer stopped: {str(e)[:200]}")
            break
    return best, best_score


def writers_room(base):
    """Pitcher -> showrunner -> writer -> blind viewer and script doctor, for up to three pitches; the clearest wins."""
    notes, plans = {}, []
    try:
        pitches = gemini_json(base(PITCHER), 1.0, _need_pitches, tag="pitches")["pitches"][:5]
        listed = "\n".join(f"{i + 1}. {p.get('idea')} | hook: {p.get('hook')} | twist: {p.get('twist')} | why: "
                           f"{p.get('why_parents_laugh')}" for i, p in enumerate(pitches))
        choice = gemini_json(base(SHOWRUNNER).replace("PITCHES", listed), 0.4, _need_pick(len(pitches)),
                             tag="showrunner")
        first = int(choice["pick"]) - 1
        notes = {"pitches": pitches, "pick": first + 1, "notes": choice.get("notes", [])}
        plans.append("Write THIS pitch, chosen by the showrunner: " + json.dumps(pitches[first], ensure_ascii=False) +
                     "\nShowrunner's notes: " + " / ".join(map(str, choice.get("notes", []))))
        plans += ["Write THIS pitch: " + json.dumps(p, ensure_ascii=False)
                  for k, p in enumerate(pitches) if k != first]
    except Exception as e:  # noqa: BLE001
        log(f"writers' room: pitching skipped: {str(e)[:200]}")
        plans = plans or ["Invent the situation yourself."]
    best, best_score = None, -2.0
    for plan in plans[:3]:          # a weak story is not patched for ever: the next pitch gets its chance
        try:
            ep = gemini_json(base(WRITER).replace("THE_PITCH", plan), 0.9, validate_episode, tag="episode")
        except Exception as e:  # noqa: BLE001
            if best is None and plan is plans[:3][-1]:
                raise
            log(f"writers' room: a pitch could not be written: {str(e)[:200]}")
            continue
        ep, score = blind_viewer(ep, notes)
        if score > best_score:
            best, best_score = ep, score
        if best_score >= 24:
            break
    notes["score"] = best_score
    log(f"writers' room: story score {best_score} of 30")
    return clean_words(best), notes


NAMES = {"LULU": "Lulu", "MAX": "Max", "MOM": "Mom", "DAD": "Dad", "GRANDMA": "Grandma", "BISCUIT": "Biscuit",
         "BEEP": "Beep"}


def named(text):
    return re.sub(r"[{}]", "", re.sub(TOKENS, lambda m: NAMES.get(m.group(1), m.group(1).title()), str(text)))


def clean_words(ep):
    """Anything spoken or shown as text uses plain names, never the picture tokens ({MAX} -> Max)."""
    for k in ("title", "description", "comment", "idea"):
        if isinstance(ep.get(k), str):
            ep[k] = named(ep[k])
    ep["tags"] = [named(t).lower() for t in ep.get("tags", [])]
    for sc in ep["scenes"]:
        for ln in sc["lines"]:
            ln["text"] = named(ln["text"])
    return ep


def validate_episode(ep):
    if not isinstance(ep, dict) or not ep.get("title") or len(ep["title"]) > 75:
        raise ValueError("title missing or too long")
    if not 8 <= len(str(ep.get("place", "")).split()) <= 40:
        raise ValueError("place needs 12-25 words")
    sc = ep.get("scenes")
    if not isinstance(sc, list) or len(sc) != SCENES:
        raise ValueError(f"need exactly {SCENES} scenes")
    for k, s in enumerate(sc):
        if not s.get("image") or not s.get("motion"):
            raise ValueError(f"scene {k + 1}: image or motion missing")
        if len(s["image"].split()) < 22:
            raise ValueError(f"scene {k + 1}: the image needs 35-60 words (place, people, object, camera)")
        if not re.search(TOKENS, s["image"]):
            raise ValueError(f"scene {k + 1}: no character token in the image")
        lines = s.get("lines") or []
        if not 1 <= len(lines) <= 2:
            raise ValueError(f"scene {k + 1}: needs 1 or 2 lines")
        words = 0
        for ln in lines:
            if ln.get("who") not in VOICES or not str(ln.get("text", "")).strip():
                raise ValueError(f"scene {k + 1}: bad line {ln}")
            words += len(str(ln["text"]).split())
        if words > 18:
            raise ValueError(f"scene {k + 1}: {words} words is too long for 5 seconds")


def channel_numbers(history):
    """The channel's Shorts older than a day with their views, matched to the series of each episode."""
    try:
        data = json.loads(get(STATS_URL) or "{}")
    except Exception as e:  # noqa: BLE001
        log(f"stats: {str(e)[:200]}")
        return []
    by_title = {h["title"]: h for h in history}
    cut = now() - datetime.timedelta(days=1)
    rows = []
    for v in data.get("shorts", []):
        try:
            published = datetime.datetime.fromisoformat(v["published"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if published > cut:
            continue
        h = by_title.get(v.get("title"), {})
        rows.append({"title": v.get("title"), "views": v.get("views", 0), "likes": v.get("likes", 0),
                     "comments": v.get("comments", 0), "series": h.get("series"), "idea": h.get("idea", "")})
    return rows


def lessons(rows):
    if len(rows) < 3:
        return "Not enough data yet: the channel is new."
    rows = sorted(rows, key=lambda r: r["views"], reverse=True)
    fmt = lambda r: f"\"{r['title']}\" ({r['views']} views, {r['likes']} likes; {r['idea']})"  # noqa: E731
    return ("Best Shorts so far: " + "; ".join(fmt(r) for r in rows[:3]) + ". Weakest: " +
            "; ".join(fmt(r) for r in rows[-2:]) + ". Lean into what the best ones share (situation, hook, "
            "characters, energy) and avoid what the weakest share.")


def pick_series(history, rows=()):
    forced = os.environ.get("LULU_SERIES", "").strip()
    if forced:
        for s in SERIES:
            if forced in (s["key"], s["name"]):
                return s
    scored = {}
    for r in rows:
        if r.get("series"):
            scored.setdefault(r["series"], []).append(r["views"])
    if len(rows) >= 8 and scored and random.random() < 0.4:      # lean into the series viewers like most
        best = max(scored, key=lambda k: sum(scored[k]) / len(scored[k]))
        for s in SERIES:
            if s["key"] == best and (not history or history[-1].get("series") != best):
                return s
    counts = {s["key"]: sum(1 for h in history if h.get("series") == s["key"]) for s in SERIES}
    last = history[-1]["series"] if history else None
    order = [s for s in SERIES if s["key"] != last] or SERIES
    return min(order, key=lambda s: (counts[s["key"]], not s.get("launch"), SERIES.index(s)))


def expand(text, short=False):
    names = SHORT_NAMES if short else LOOKS
    return re.sub(TOKENS, lambda m: names[m.group(1)], text)



# ------------------------------------------------------------------ the GPU helper's results
def get(url, binary=False):
    try:
        with urllib.request.urlopen(url + ("&" if "?" in url else "?") + f"t={int(time.time())}", timeout=300) as r:
            data = r.read()
            return data if binary else data.decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def gpu_result(pending, dst):
    """(state, manifest): "done" once the helper has handed back this job's files (downloaded into dst), else
    "pushed"/"waiting"."""
    raw = get(GPU_RAW + "manifest.json")
    man = json.loads(raw) if raw else {}
    if man.get("key") != f"{pending['id']}#{pending.get('attempt', 1)}":
        return "waiting", man
    if man.get("status") != "done":
        return man.get("status", "waiting"), man
    os.makedirs(dst, exist_ok=True)
    for name in man.get("files", []):
        data = get(GPU_RAW + name, binary=True)
        if data:
            open(os.path.join(dst, name), "wb").write(data)
    return "done", man


def picture_prompt(ep, s):
    return (STYLE + expand(s["image"]) + " The setting is always: " + expand(str(ep.get("place", "")).strip(". ")) + ". Each character appears only once in the picture (no twins, no duplicates, "
            "no reflections of people), natural hands with five fingers. No text, no letters, no watermark.")


def still_jobs(ep, seed, scenes=None):
    """A drawing round: a few candidate pictures for every scene (or only for `scenes`), no motion."""
    return [{"name": f"p{i:02d}_{c}", "w": IMG_W, "h": IMG_H, "seed": seed + 100 * c + i,
             "image": picture_prompt(ep, s)}
            for i, s in enumerate(ep["scenes"]) if scenes is None or i in scenes for c in range(CANDIDATES)]


def episode_jobs(ep, seeds):
    """Second GPU round: the chosen picture of each scene (same prompt and seed = same picture) and its motion."""
    return [{"name": f"s{i:02d}", "i": i, "w": IMG_W, "h": IMG_H, "seed": seeds[i], "image": picture_prompt(ep, s),
             "motion": re.sub(r"\s*\b(in )?slow[- ]motion\b", "", expand(s["motion"], short=True))
             + ". Fast, energetic, exaggerated cartoon acting with big clear movement from the very first frame, "
             "Pixar-style 3D animation, the same characters with the same faces and clothes, everything they hold "
             "stays in their hands, the same room, no text"}
            for i, s in enumerate(ep["scenes"])]


PICKER = """You are the very strict art director of a 3D Pixar-style animated family comedy. The image shows COLS \
candidate pictures (1 = left) for ONE shot of this story:
STORY

THIS SHOT is number NUMBER: WANTED
The place of the whole episode: PLACE

First write for each candidate what a stranger would literally see in it, including anything odd. Then score each 1-10:
- 1-3 if anything is wrong or creepy: a loose body part, a monster, a giant or floating thing, fused bodies, a person \
twice, extra limbs, a wrong person, dirt or wounds on a face;
- 4-6 if it is clean but does not show this shot's beat: the action, the emotion or the important object is missing, \
or it is clearly another place;
- 7-10 only if a stranger understands the beat from the picture alone.
Pick the best one. Write "motion" for it from what is REALLY in the picture: one sentence, one big fast body or face \
action that starts at once from that pose and tells the beat, plus a simple camera move. Never use an object that is not \
in the picture. Call the people: PEOPLE.
If the best score is under 7, also write "fix": a new image description (35-60 words, simple staging that a picture \
model can draw, people written as the tokens {LULU}, {MAX}, {MOM}, {DAD}, {GRANDMA}, {BISCUIT}, {BEEP}) that tells the \
same beat and still fits the spoken line.

Return ONLY this JSON: {"seen": ["...", "..."], "scores": [1, 1, 1], "pick": 1, "motion": "...", "fix": ""}"""


def pick_stills(pending, raw):
    """The art director judges each scene's candidates on their own. Scenes without a good picture are described anew and
    drawn again (twice at most); when all are settled, the next GPU round animates exactly the chosen pictures."""
    ep, n = pending["ep"], len(pending["ep"]["scenes"])
    seeds = {j["name"]: j["seed"] for j in pending["jobs"]}
    chosen = pending.setdefault("chosen", {})
    last = pending.get("draws", 1) >= 3
    story = "\n".join(f"{k + 1}. {named(s['image'])} SAID: " + " / ".join(f"{ln['who']}: {ln['text']}" for ln in s["lines"])
                      for k, s in enumerate(ep["scenes"]))

    def check(d):
        if not isinstance(d, dict) or not isinstance(d.get("scores"), list) or not d.get("motion"):
            raise ValueError("incomplete verdict")
        [float(x) for x in d["scores"]], int(d["pick"])
    again = []
    for i, s in enumerate(ep["scenes"]):
        have = [c for c in range(CANDIDATES) if os.path.exists(os.path.join(raw, f"p{i:02d}_{c}.png"))]
        if not have:
            if str(i) in chosen:
                continue
            return f"candidate pictures missing for scene {i + 1}"
        grid = Image.new("RGB", (len(have) * 480, 832), "white")
        for k, c in enumerate(have):
            grid.paste(Image.open(os.path.join(raw, f"p{i:02d}_{c}.png")).convert("RGB").resize((480, 832)), (k * 480, 0))
        buf = io.BytesIO()
        grid.save(buf, "JPEG", quality=90)
        prompt = (PICKER.replace("COLS", str(len(have))).replace("STORY", story).replace("NUMBER", str(i + 1))
                  .replace("WANTED", f"{named(s['image'])} | action: {named(s['motion'])}")
                  .replace("PLACE", named(ep.get("place", ""))).replace("PEOPLE", ", ".join(SHORT_NAMES.values())))
        try:
            d = gemini_json(prompt, 0.2, check, tag=f"art director, scene {i + 1}", images=[buf.getvalue()])
            k = max(0, min(len(have) - 1, int(d["pick"]) - 1))
            score = float(d["scores"][k]) if k < len(d["scores"]) else 5.0
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log(f"art director skipped scene {i + 1}: {str(e)[:200]}")
            d, k, score = {}, 0, 7.0
        log(f"scene {i + 1}: picture {have[k] + 1} scores {score}: {str(d.get('seen'))[:300]}")
        old = chosen.get(str(i))
        if old is None or score > old["score"]:
            chosen[str(i)] = {"seed": seeds[f"p{i:02d}_{have[k]}"], "image": s["image"], "score": score,
                              "motion": str(d.get("motion") or s["motion"]).strip()}
        if chosen[str(i)]["score"] < 7 and not last:
            again.append(i)
            fix = str(d.get("fix", "")).strip()
            if len(fix.split()) >= 15 and re.search(TOKENS, fix):
                s["image"] = fix
    pending.update(attempt=pending.get("attempt", 1) + 1, pushed_at=now().isoformat(),
                   picks=[[i, chosen[str(i)]["score"]] for i in range(n)])
    if again:
        log(f"drawn again: scenes {[i + 1 for i in again]}")
        pending.update(draws=pending.get("draws", 1) + 1,
                       jobs=still_jobs(ep, random.randint(1, 10**6), scenes=again))
        return None
    weak = sorted(c["score"] for c in chosen.values())
    if weak[0] < 4 or weak[2] < 6:       # only a wrong picture, or half an episode of poor ones, stops it
        pending["retries"] = 1           # not worth animating: dropped, and the next tick writes a new episode
        return f"pictures not good enough after {pending.get('draws', 1)} rounds: {pending['picks']}"
    for i, s in enumerate(ep["scenes"]):
        s.update(image=chosen[str(i)]["image"], motion=chosen[str(i)]["motion"])
    pending.update(stage="clips", jobs=episode_jobs(ep, [chosen[str(i)]["seed"] for i in range(n)]))
    return None


# ------------------------------------------------------------------ sound and pictures
def wav_read(path):
    with wave.open(path, "rb") as r:
        sr, ch = r.getframerate(), r.getnchannels()
        x = np.frombuffer(r.readframes(r.getnframes()), "<i2").astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != 24000:
        x = np.interp(np.arange(0, len(x) * 24000 / sr) * sr / 24000, np.arange(len(x)), x).astype(np.float32)
    # trim silence at both ends
    idx = np.where(np.abs(x) > 0.01)[0]
    if len(idx):
        x = x[max(0, idx[0] - 600):idx[-1] + 2400]
    return x


def wav_write(path, x):
    y = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(y.tobytes())


def ass_time(t):
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def ass_text(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")").upper()


def scene_video(src_kind, src, dur, dst, span=None):
    """One scene of exactly `dur` seconds at 1080x1920, 32 fps, no sound. A clip plays only its clean part `span`
    (seconds), up to MOTION_SPEED faster; when that is shorter than the line it runs back again, never freezes."""
    fit = "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920"
    if src_kind == "clip":
        a, b = span
        speed = min(MOTION_SPEED, max(1.0, (b - a) / dur))
        one = (b - a) / speed
        legs = max(1, int(np.ceil((dur + 0.05) / one)))
        graph = (f"[0:v]trim={a:.3f}:{b:.3f},setpts=(PTS-STARTPTS)/{speed:.4f},{fit},"
                 f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,format=yuv420p")
        if legs > 1:
            graph += f",split={legs}" + "".join(f"[l{k}]" for k in range(legs)) + ";"
            graph += "".join(f"[l{k}]{'reverse,' if k % 2 else ''}setpts=PTS-STARTPTS[m{k}];" for k in range(legs))
            graph += "".join(f"[m{k}]" for k in range(legs)) + f"concat=n={legs}:v=1:a=0"
        graph += f",tpad=stop_mode=clone:stop_duration=0.3,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v]"
        sh(["ffmpeg", "-y", "-v", "error", "-i", src, "-filter_complex", graph, "-map", "[v]", "-an", "-r", str(FPS),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", dst], timeout=2400)
    else:      # no usable clip: a quick punch-in on the still
        frames = int(round(dur * FPS))
        vf = (f"scale=2160:3840:force_original_aspect_ratio=increase:flags=lanczos,crop=2160:3840,"
              f"zoompan=z='1+0.22*(1-pow(1-min(on/{max(1, frames - 1)},1),3))':"
              f"x='iw/2-(iw/zoom/2)':y='ih*0.42-(ih/zoom*0.42)':d={frames}:s=1080x1920:fps={FPS},format=yuv420p")
        sh(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", src, "-vf", vf, "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", dst], timeout=1200)


def caption_chunks(text, most=4):
    """Short captions that never run across a sentence end and never leave one lost word behind."""
    out = []
    for part in re.findall(r"[^.!?]+[.!?]*[\"']*", str(text)):
        words = part.split()
        if not words:
            continue
        n = -(-len(words) // most)
        size, extra = divmod(len(words), n)
        at = 0
        for k in range(n):
            step = size + (1 if k < extra else 0)
            out.append(words[at:at + step])
            at += step
    return out


def start_episode(history, dry=False):
    rows = channel_numbers(history)
    series = pick_series(history, rows)
    number = sum(1 for h in history if h.get("series") == series["key"]) + 1
    earlier = "; ".join(f"{h['title']} ({h.get('idea', '')})" for h in history[-40:]) or "none yet"
    timely, facts = context.build()
    lesson = lessons(rows)

    def base(text):
        return (text.replace("SERIES_NAME", series["name"]).replace("SERIES_ABOUT", series["about"])
                .replace("EPISODE_NO", str(number)).replace("EARLIER", earlier).replace("TIMELY", timely)
                .replace("LESSONS", lesson))
    ep, room = writers_room(base)
    if dry:      # mode "write": the writers' room only, nothing queued
        report(step="dry run", series=series["name"], episode=number, room=room, episode_json=ep, timely=facts)
        return
    jobs = still_jobs(ep, random.randint(1, 10**6))
    pending = {"kind": "episode", "stage": "stills", "id": uuid.uuid4().hex[:12], "attempt": 1, "series": series["key"],
               "series_name": series["name"], "episode": number, "ep": ep, "jobs": jobs,
               "timely_soon": [(d, w) for d, w in facts.get("soon", []) if d <= str(now().date() + datetime.timedelta(days=4))],
               "pushed_at": now().isoformat()}
    store("pending.json", pending)
    report(step="started", title=ep["title"], series=series["name"], episode=number, idea=ep.get("idea", ""),
           timely=facts, room=room)


REVIEWER = """You are the picture reviewer of a 3D Pixar-style animated family comedy channel. The image shows \
SCENE_COUNT animated shots, one per row, each as 8 numbered-in-order frames from start (1, left) to end (8, right). What each shot should \
show:
SCENES

For each row give the longest run of consecutive frames that is clean enough to publish. A frame is broken ONLY for \
clear, visible defects: melting or distorted faces, extra or missing limbs, fingers or eyes, a character turning into \
another one, bodies merging, an object vanishing or changing into another, noise, text, or anything creepy. Small \
imperfections and simple motion are fine. All clean: from 1, to 8. Nothing usable: from 0, to 0.

Return ONLY this JSON: {"shots": [{"row": 1, "from": 1, "to": 8, "problem": ""}]}"""


def review_clips(ep, raw):
    """The picture reviewer: a vision agent that finds the clean part of every animated shot.
    Returns {scene: (start, end) in seconds, or None when nothing is usable} and its notes."""
    rows, names, lengths = [], [], {}
    marks = [(k + 0.5) / 8 for k in range(8)]
    for i in range(len(ep["scenes"])):
        src = next((os.path.join(raw, f"{p}_{i:02d}.mp4") for p in ("up", "clip")
                    if os.path.exists(os.path.join(raw, f"{p}_{i:02d}.mp4"))), None)
        if not src:
            continue
        lengths[i] = float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src]))
        try:
            row = Image.new("RGB", (8 * 200, 356), "white")
            for k, f in enumerate(marks):
                jpg = os.path.join(WORK, f"rev_{i:02d}_{k}.jpg")
                sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{lengths[i] * f:.2f}", "-i", src, "-frames:v", "1",
                    "-vf", "scale=200:-2", jpg])
                row.paste(Image.open(jpg).convert("RGB").resize((200, 356)), (k * 200, 0))
            rows.append(row)
            names.append(i)
        except Exception as e:  # noqa: BLE001
            log(f"reviewer: scene {i}: {str(e)[:160]}")
    spans = {i: (0.0, n) for i, n in lengths.items()}
    if not rows:
        return spans, {}
    sheet = Image.new("RGB", (1600, 356 * len(rows)), "white")
    for k, row in enumerate(rows):
        sheet.paste(row, (0, k * 356))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=88)
    wanted = "\n".join(f"Row {k + 1}: {named(ep['scenes'][i]['image'])[:300]} | motion: "
                       f"{named(ep['scenes'][i]['motion'])[:160]}" for k, i in enumerate(names))

    def check(d):
        if not isinstance(d, dict) or not isinstance(d.get("shots"), list):
            raise ValueError("no shots")
    try:
        verdict = gemini_json(REVIEWER.replace("SCENE_COUNT", str(len(rows))).replace("SCENES", wanted), 0.2, check,
                              tag="picture reviewer", images=[buf.getvalue()])
    except (Exception, SystemExit) as e:  # noqa: BLE001
        log(f"reviewer skipped: {str(e)[:200]}")
        return spans, {"reviewer": "skipped"}
    notes = {}
    for shot in verdict["shots"]:
        try:
            k, a, b = int(shot.get("row")) - 1, int(shot.get("from")), int(shot.get("to"))
        except (TypeError, ValueError):
            continue
        if not 0 <= k < len(names) or (a <= 1 and b >= 8):
            continue
        i = names[k]
        n = lengths[i]
        spans[i] = None
        if 1 <= a < b <= 8:      # stay between the frames that were seen to be clean
            spans[i] = (0.0 if a == 1 else marks[a - 1] * n, n if b == 8 else marks[b - 1] * n)
        notes[i] = f"frames {a}-{b}: {str(shot.get('problem', ''))[:200]}"
    log(f"reviewer: {spans}: {notes}")
    return spans, notes


def finish_episode(pending, raw, done, history):
    ep, series_name, number = clean_words(pending["ep"]), pending["series_name"], pending["episode"]
    os.makedirs(WORK, exist_ok=True)
    stills = [os.path.join(raw, f"s{i:02d}.png") for i in range(len(ep["scenes"]))]
    if not all(os.path.exists(p) for p in stills):
        return f"pictures missing: {done.get('failed', {})}"
    moving = sum(1 for i in range(len(ep["scenes"]))
                 if any(os.path.exists(os.path.join(raw, f"{p}_{i:02d}.mp4")) for p in ("up", "clip")))
    if moving < 4:
        return f"only {moving} moving scenes: {json.dumps(done.get('failed', {}))[:600]}"
    sheet = Image.new("RGB", (3 * 240, 2 * 416), "white")
    for i, p in enumerate(stills[:6]):
        sheet.paste(Image.open(p).convert("RGB").resize((240, 416)), ((i % 3) * 240, (i // 3) * 416))
    sheet.save(os.path.join(OUT, "sheet.jpg"), quality=88)
    voice_used = {}
    for i, s in enumerate(ep["scenes"]):
        for k, ln in enumerate(s["lines"]):
            v, style = VOICES[ln["who"]]
            voice_used[ln["who"]] = say(ln["text"].strip(), v, style, os.path.join(WORK, f"line_{i:02d}_{k}.wav"),
                                        VOICE_FALLBACK.get(v))
    clean, review_notes = review_clips(ep, raw)
    if sum(1 for v in clean.values() if v) < 4 and pending.get("retries", 0) < 1:
        return f"too few clean moving scenes: {review_notes}"
    font_dir = os.path.join(WORK, "fonts")         # Luckiest Guy (Apache-2.0, Google Fonts), kept in engine/
    os.makedirs(font_dir, exist_ok=True)
    shutil.copy(os.path.join(HERE, "LuckiestGuy-Regular.ttf"), font_dir)

    audio, events, scene_files, t0, used = [], [], [], 0.0, {}
    for i, s in enumerate(ep["scenes"]):
        src = next((os.path.join(raw, f"{p}_{i:02d}.mp4") for p in ("up", "clip")
                    if os.path.exists(os.path.join(raw, f"{p}_{i:02d}.mp4"))), None)
        if not clean.get(i):
            src = None
        parts, cur, spans = [np.zeros(int(LEAD * 24000), np.float32)], LEAD, []
        for k, ln in enumerate(s["lines"]):
            w = os.path.join(WORK, f"line_{i:02d}_{k}.wav")
            sh(["ffmpeg", "-y", "-v", "error", "-i", w, "-filter:a", f"atempo={VOICE_SPEED}", "-ar", "24000", "-ac", "1",
                w + ".fast.wav"])
            x = wav_read(w + ".fast.wav")
            spans.append((cur, cur + len(x) / 24000, ln))
            parts.append(x)
            cur += len(x) / 24000
            if k + 1 < len(s["lines"]):
                parts.append(np.zeros(int(GAP * 24000), np.float32))
                cur += GAP
        dur = round(max(cur + TAIL, MIN_SCENE_S) * FPS) / FPS     # cut right after the line, on a whole frame
        a = np.concatenate(parts)
        audio.append(np.concatenate([a, np.zeros(max(0, int(dur * 24000) - len(a)), np.float32)]))
        for st, en, ln in spans:
            words = str(ln["text"]).split()
            chunks = caption_chunks(ln["text"])
            per, c0 = (en - st) / max(1, len(words)), st
            for ch in chunks:
                c1 = c0 + per * len(ch)
                events.append((t0 + c0, t0 + c1 + (0.25 if ch is chunks[-1] else 0.0), ln["who"], " ".join(ch)))
                c0 = c1
        dst = os.path.join(WORK, f"scene_{i:02d}.mp4")
        scene_video("clip" if src else "still", src or stills[i], dur, dst, clean.get(i))
        used[i] = "motion" if src else "still"
        scene_files.append(dst)
        t0 += dur
        log(f"scene {i}: {dur:.2f}s ({used[i]})")
    events.sort()
    for j in range(len(events) - 1):          # one caption on screen at a time
        if events[j][1] > events[j + 1][0] - 0.02:
            events[j] = (events[j][0], events[j + 1][0] - 0.02, events[j][2], events[j][3])
    wav_write(os.path.join(WORK, "voice.wav"), np.concatenate(audio))
    with open(os.path.join(WORK, "list.txt"), "w") as f:
        for p in scene_files:
            f.write(f"file '{os.path.abspath(p)}'\n")
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(WORK, "list.txt"),
        "-c", "copy", os.path.join(WORK, "video.mp4")])
    ass = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "WrapStyle: 0", "",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
           "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
           "MarginL, MarginR, MarginV, Encoding",
           f"Style: Cap,{FONT_NAME},100,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,0,0,0,0,100,100,2,0,1,7,4,2,"
           "70,70,640,1", "", "[Events]",
           "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for st, en, who, text in events:
        col = CAPTION_COLOURS.get(who, "&H00FFFFFF")
        ass.append(f"Dialogue: 0,{ass_time(st)},{ass_time(en)},Cap,,0,0,0,,"
                   f"{{\\c{col}\\fscx78\\fscy78\\t(0,90,\\fscx100\\fscy100)}}{ass_text(text)}")
    open(os.path.join(WORK, "captions.ass"), "w", encoding="utf-8").write("\n".join(ass) + "\n")
    final = os.path.join(OUT, "short.mp4")
    sh(["ffmpeg", "-y", "-v", "error", "-i", os.path.join(WORK, "video.mp4"), "-i", os.path.join(WORK, "voice.wav"),
        "-vf", f"ass={os.path.join(WORK, 'captions.ass')}:fontsdir={font_dir}",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000", "-c:v", "libx264", "-preset", "medium",
        "-crf", "20", "-maxrate", "8M", "-bufsize", "16M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", final], timeout=2400)
    length = float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", final]))
    digest = hashlib.sha256(open(final, "rb").read()).hexdigest()
    tags = [str(t).strip().lstrip("#") for t in ep.get("tags", []) if str(t).strip()][:15]
    desc = (ep.get("description", "").strip() + f"\n\n{series_name} • Episode {number}\n\n" +
            " ".join(hashtags(pending["series"], pending.get("timely_soon", []))))
    meta = {"title": ep["title"].strip(), "description": desc, "tags": tags, "sha256": digest,
            "made_at": now().isoformat(), "series": pending["series"], "series_name": series_name, "episode": number,
            "seconds": round(length, 1), "idea": ep.get("idea", ""), "comment": str(ep.get("comment", "")).strip()}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1, ensure_ascii=False)
    history.append({k: meta[k] for k in ("title", "series", "episode", "made_at", "idea", "sha256")})
    store("history.json", history)
    store("pending.json", None)
    report(step="made", title=meta["title"], seconds=meta["seconds"], scenes=used, voices=voice_used,
           kaggle_secs=done.get("secs"), review=review_notes, picks=pending.get("picks"))
    return None


# 2026-12 research (Virlo 7-day TikTok/IG data, vidIQ, YouTube rules): 3-5 hashtags, #shorts first; YouTube shows
# three of them above the title
SERIES_TAGS = {"trend": "#trend", "out": "#momlife",
               "mischief": "#toddlerlife", "vs_max": "#siblings", "dad_alone": "#dadlife", "biscuit": "#dogmomlife",
               "grandma": "#grandma", "robot": "#aicomedy", "first_time": "#toddlerlife"}
SEASON_TAGS = [("christmas", "#christmas"), ("boxing", "#christmasbreak"), ("new year", "#newyear"),
               ("halloween", "#halloween"), ("valentine", "#valentinesday"), ("easter", "#easter"),
               ("thanksgiving", "#thanksgiving"), ("mother", "#mothersday"), ("father", "#fathersday")]


def hashtags(series_key, soon):
    tags = ["#shorts", "#funnytoddler", SERIES_TAGS.get(series_key, "#toddlerlife")]
    for _, what in soon[:2]:
        hit = next((t for k, t in SEASON_TAGS if k in what.lower()), None)
        if hit:
            tags.append(hit)
            break
    tags.append("#parentinghumor")
    return list(dict.fromkeys(tags))[:5]


def episode_done():
    if os.path.exists(os.path.join(STATE, "redo.json")):
        store("redo.json", None)


def made_today(history):
    today = now().date().isoformat()
    return sum(1 for h in history if str(h.get("made_at", "")).startswith(today))


def tick(force=False):
    history = load("history.json", [])
    pending = load("pending.json", None)
    if pending:
        age = (now() - datetime.datetime.fromisoformat(pending["pushed_at"])).total_seconds() / 3600
        raw = os.path.join(WORK, "raw")
        st, man = gpu_result(pending, raw)
        title = pending.get("ep", {}).get("title", pending.get("kind"))
        if st != "done":
            if age > GIVE_UP_HOURS:
                store("pending.json", None)
                report(step="dropped", problem=f"no GPU result after {age:.0f} h", title=title)
            else:
                report(step="waiting for the GPU", gpu=st, hours=round(age, 1), title=title)
            return
        if pending.get("kind") == "art":
            os.makedirs(ART_OUT, exist_ok=True)
            for name in os.listdir(raw):
                shutil.copy(os.path.join(raw, name), ART_OUT)
            store("pending.json", None)
            report(step="art ready", files=sorted(os.listdir(ART_OUT)))
            return
        if pending.get("stage") == "stills":
            problem = pick_stills(pending, raw)
            if problem is None:
                store("pending.json", pending)
                report(step="pictures judged, next: " + pending["stage"], title=title, picks=pending["picks"])
                return
        else:
            try:
                problem = finish_episode(pending, raw, {"secs": man.get("secs"), "failed": man.get("failed")}, history)
            except Exception as e:  # noqa: BLE001 — a crash must never keep an episode stuck: retry once, then drop
                log(traceback.format_exc()[-3000:])
                problem = f"assembly failed: {type(e).__name__}: {str(e)[:300]}"
        if problem is None:
            episode_done()
            return
        if pending.get("retries", 0) < 1:          # once more with the same episode, other seeds
            for j in pending["jobs"]:
                j["mseed"] = j.get("mseed", 0) + 1000
            pending.update(attempt=pending.get("attempt", 1) + 1, retries=pending.get("retries", 0) + 1,
                           pushed_at=now().isoformat(), last_problem=problem)
            store("pending.json", pending)
            report(step="asked the GPU again", problem=problem, title=title)
        else:
            store("pending.json", None)
            store("redo.json", {"tries": load("redo.json", {"tries": 0})["tries"] + 1})
            report(step="dropped, a new episode starts with the next tick", problem=problem, title=title)
        return
    redo = load("redo.json", {"tries": 0})["tries"]
    if redo > 2:                     # three episodes dropped in a row: wait for the normal hour, save GPU time
        redo = 0
    if force or redo or (made_today(history) < DAILY and now().hour >= START_HOUR):
        start_episode(history)
    else:
        report(step="idle", made_today=made_today(history))


def art():
    """Queue profile pictures (1024x1024), safe-area banners (2048x560) and full desktop bands (2560x432, content in
    the middle) from Z-Image for the GPU helper; the hourly
    tick downloads them into ART_OUT, which the workflow keeps as an artifact."""
    profile = (STYLE.replace("vertical frame, ", "square frame, ") + "close-up portrait of " + LOOKS["LULU"] +
               ", big mischievous happy smile, holding a small paintbrush, a tiny dot of pink paint on her nose, her "
               "face centered and filling the middle of the frame, plain soft pastel mint background with a gentle "
               "glow, nothing else in the picture")
    wide = (STYLE.replace("vertical frame, ", "wide panoramic frame, ") + "an ultra-wide YouTube channel banner "
            "strip. In the center, big bold rounded colorful 3D cartoon title letters on one line that read "
            "\"Lulu's Little Mischief\". On the left, " + LOOKS["LULU"] + ", waist-up, waving with a paintbrush and a "
            "cheeky grin, her whole head with the bows inside the frame. On the right, " + LOOKS["BISCUIT"] + ", head "
            "and shoulders, smiling, his whole head inside the frame. Soft pastel sky-blue wall with a few colorful "
            "paint splashes behind them")
    band = (STYLE.replace("vertical frame, ", "ultra-wide panoramic frame, ") + "a YouTube channel banner, very "
            "wide and short. ALL the content sits in the middle 60 percent of the width: big bold rounded glossy 3D "
            "cartoon title letters on one line that read \"Lulu's Little Mischief\", with " + LOOKS["LULU"] +
            ", waist-up, giggling and waving a paintbrush on the left of the title, and " + LOOKS["BEEP"] + " plus " +
            LOOKS["BISCUIT"] + " peeking in on the right of the title, all heads fully inside the frame. Both outer "
            "fifths of the picture are only the soft pastel sky-blue playroom wall with a few small colorful paint "
            "splashes and confetti, no characters there")
    jobs = [{"name": f"profile_{k}", "w": 1024, "h": 1024, "seed": 901 + k, "image": profile} for k in range(4)]
    jobs += [{"name": f"wide_{k}", "w": 2048, "h": 560, "seed": 701 + k, "image": wide} for k in range(4)]
    jobs += [{"name": f"band_{k}", "w": 2560, "h": 432, "seed": 801 + k, "image": band} for k in range(4)]
    if load("pending.json", None):
        report(step="art waits: an episode is in progress")
        return
    store("pending.json", {"kind": "art", "id": uuid.uuid4().hex[:12], "attempt": 1, "jobs": jobs,
                           "pushed_at": now().isoformat()})
    report(step="art queued for the GPU")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tick"
    try:
        if mode == "art":
            art()
        elif mode == "write":
            start_episode(load("history.json", []), dry=True)
        else:
            tick(force=(mode == "start"))
    except Exception:  # noqa: BLE001
        report(step="error", error=traceback.format_exc()[-2000:])
        raise
