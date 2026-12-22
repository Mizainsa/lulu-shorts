# Lulu's Little Mischief

The engine of the YouTube Shorts channel **Lulu's Little Mischief** ([@LuluLittleMischief](https://www.youtube.com/@LuluLittleMischief)):
English 3D cartoon Shorts about Lulu, a 3-year-old whose innocent mischief drives her family crazy. A separate
project with its own Google account, Gemini key and repository; the GPU work runs on the owner's Kaggle account.

## How an episode is made (all free)
1. **Writing:** Gemini (the channel's own free key) writes one episode of one of six series: 6 scenes, short
   spoken lines, a hook, an escalation and a twist, and never repeats an earlier episode.
2. **Pictures:** Z-Image-Turbo draws every scene on the owner's free Kaggle GPU (T4 x2, 30 hours a week).
3. **Motion:** Wan2.2-I2V moves every picture for 5 seconds on the same Kaggle job; Real-ESRGAN brings it to 1080x1920.
4. **Voices and captions:** Gemini TTS (one fixed voice per character), big word captions, 32 fps, loudness -14 LUFS.
5. **Publishing:** the finished Short goes to the `out` branch; the channel's uploader (Google Apps Script on the
   channel's own account, `engine/uploader.gs`) publishes it within 30 minutes.

## Running
- `.github/workflows/lulu.yml` runs every hour: it finishes the episode Kaggle has made, or starts the day's episode
  (one a day from 15:00 UTC). An episode waiting on Kaggle is kept in `pending.json` on the `state` branch, so a busy
  Kaggle only delays it.
- Manual: run the workflow with mode `start` (an episode now) or `art` (profile pictures and banners).
- Secrets: `GEMINI_API_KEY` (the channel's Google account), `KAGGLE_API_TOKEN` (the owner's Kaggle account `wondervault`).

## Files
- `engine/cast.py` — the characters' looks and voices, the six series.
- `engine/make.py` — the episode, the hourly tick, the channel art.
- `engine/kernel_main.py`, `engine/kernel_worker.py` — the Kaggle GPU job (pictures and motion).
- `engine/common.py` — Gemini text and voices.
- `engine/uploader.gs` — the channel's uploader (Apps Script).
- `engine/LuckiestGuy-Regular.ttf` — caption font (Apache-2.0, Google Fonts).
