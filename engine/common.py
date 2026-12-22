"""Shared helpers of the Lulu engine: Gemini text and Gemini voices (the channel's own free Gemini key), logging."""
import base64, io, json, os, re, time, wave

import requests

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
TEXT_PREFS = ["gemini-3-flash", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash",
              "gemini-3.1-flash-lite", "gemini-2.5-flash"]
TTS_MODELS = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
VERSIONED = re.compile(r"^gemini-(\d+(?:\.\d+)?)-(flash|pro)")
KEYS = [k.strip() for k in os.environ.get("GEMINI_API_KEY", "").split(",") if k.strip()]
_KEY_AT = [0]
_DEAD = set()
_MODELS = []


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def key():
    if not KEYS:
        raise SystemExit("no Gemini key")
    return KEYS[_KEY_AT[0]]


def next_key():
    if _KEY_AT[0] + 1 < len(KEYS):
        _KEY_AT[0] += 1
        _DEAD.clear()
        log(f"Gemini limit: switched to key {_KEY_AT[0] + 1}")
        return True
    return False


def models():
    if not _MODELS:
        token = None
        while True:
            r = requests.get(f"{GEMINI}/models", headers={"x-goog-api-key": key()}, timeout=60,
                             params={"pageSize": 1000, **({"pageToken": token} if token else {})})
            r.raise_for_status()
            js = r.json()
            _MODELS.extend(m["name"].split("/", 1)[1] for m in js.get("models", [])
                           if "generateContent" in m.get("supportedGenerationMethods", []))
            token = js.get("nextPageToken")
            if not token:
                break
    return _MODELS


def ranked():
    avail = [m for m in models() if not any(x in m for x in ("tts", "image", "embedding", "live", "audio",
                                                              "computer", "robotics", "customtools", "transcribe"))]
    out = []
    for p in TEXT_PREFS:
        out += [m for m in sorted((m for m in avail if m == p or m.startswith(p + "-")),
                                  key=lambda m: ("preview" in m, m)) if m not in out]
    rest = sorted((m for m in avail if m not in out and VERSIONED.match(m)),
                  key=lambda m: (VERSIONED.match(m).group(2) != "flash", "lite" in m,
                                 -float(VERSIONED.match(m).group(1)), "preview" in m, m))
    return [m for m in out + rest if m not in _DEAD]


def extract_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if start < 0:
            raise ValueError("no JSON in the reply")
        return json.loads(text[start:text.rfind("}" if text[start] == "{" else "]") + 1])


def gemini_json(prompt, temperature=0.9, validate=None, tag="text", images=()):
    """JSON from the best free Gemini model; images = JPEG bytes shown to the model with the prompt."""
    errors = []
    parts = [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}} for b in images]
    for model in ranked():
        for attempt in range(2):
            try:
                body = {"contents": [{"role": "user", "parts": parts + [{"text": prompt}]}],
                        "generationConfig": {"temperature": temperature, "maxOutputTokens": 16000,
                                             "responseMimeType": "application/json"}}
                r = requests.post(f"{GEMINI}/models/{model}:generateContent", json=body,
                                  headers={"x-goog-api-key": key()}, timeout=600)
                if r.status_code == 429 and next_key():
                    raise RuntimeError("HTTP 429: next key")
                if r.status_code in (403, 404) or (r.status_code == 429 and attempt == 1):
                    _DEAD.add(model)
                if r.status_code in (403, 404, 429):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                cand = r.json()["candidates"][0]
                data = extract_json("".join(p.get("text", "") for p in cand["content"]["parts"]
                                            if not p.get("thought")))
                if validate:
                    validate(data)
                log(f"{tag}: {model}")
                return data
            except Exception as e:  # noqa: BLE001
                errors.append(f"{model}: {str(e)[:200]}")
                log(f"{tag} via {model} failed: {str(e)[:200]}")
                if model in _DEAD:
                    break
                time.sleep(6 * (attempt + 1))
    raise RuntimeError(f"every Gemini model failed for {tag}: " + " | ".join(errors[-4:]))


def _pcm_to_wav(data, mime, path):
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data), "rb") as r:
            ch, sw, rate = r.getnchannels(), r.getsampwidth(), r.getframerate()
            frames = r.readframes(r.getnframes())
    else:
        m = re.search(r"rate=(\d+)", mime or "")
        ch, sw, rate, frames = 1, 2, int(m.group(1)) if m else 24000, data
    with wave.open(path, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(rate)
        w.writeframes(frames)


def static_bursts(path):
    """Seconds of loud broadband noise (reply bytes played as sound), as in the other engines' voice check."""
    import numpy as np
    with wave.open(path, "rb") as r:
        sr, ch = r.getframerate(), r.getnchannels()
        x = np.frombuffer(r.readframes(r.getnframes()), "<i2").astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    fl, hits = int(0.03 * sr), []
    win = np.hanning(fl)
    for i in range(0, len(x) - fl, fl):
        seg = x[i:i + fl]
        rms = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        spec = np.abs(np.fft.rfft(seg * win)) + 1e-9
        if rms > -12 and np.exp(np.mean(np.log(spec))) / np.mean(spec) > 0.5:
            hits.append(round(i / sr, 2))
    return hits


def say(text, voice, style, out, fallback=None):
    """One spoken line with Gemini TTS (free tier) into a WAV file."""
    last = ""
    voices = [voice] + ([fallback] if fallback else [])
    for v in voices:
        for model in TTS_MODELS:
            body = {"contents": [{"role": "user", "parts": [{"text": text, "speech_metadata": {"style": style}}]}],
                    "generationConfig": {"responseModalities": ["AUDIO"],
                                         "speechConfig": {"voiceConfig": {"voice": v}}}}
            for attempt in range(5):
                r = requests.post(f"{GEMINI}/models/{model}:generateContent", json=body, timeout=180,
                                  headers={"x-goog-api-key": key(), "Content-Type": "application/json"})
                if r.status_code == 200:
                    try:
                        part = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
                    except (KeyError, IndexError, ValueError):
                        last = f"{model}/{v}: no audio"
                        continue
                    _pcm_to_wav(base64.b64decode(part["data"]), part.get("mimeType", ""), out + ".part")
                    if len(static_bursts(out + ".part")) >= 2 and attempt < 3:
                        last = f"{model}/{v}: static"
                        continue
                    os.replace(out + ".part", out)
                    return v
                last = f"{model}/{v}: HTTP {r.status_code} {r.text[:160]}"
                if r.status_code == 429 and next_key():
                    continue
                if r.status_code in (429, 500, 503):
                    time.sleep(15 * (attempt + 1))
                    continue
                break
            log(f"voice: {last}")
    raise RuntimeError(f"no voice for «{text[:40]}»: {last}")
