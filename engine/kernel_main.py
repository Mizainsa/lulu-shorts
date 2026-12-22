# Body of the Lulu job on Kaggle (free T4 x2). The GPU helper (tools/lulu_gpu.py in Mizainsa/yt-auto) puts JOBS, BUDGET and WORKER (the text of
# engine/kernel_worker.py) in front of it. Every step runs in a fresh Python process (see kernel_worker.py):
# the pictures on both cards at once, then the motion model's text encoder, then one process per clip.
# Writes to /kaggle/working: <name>.png per picture, up_NN.mp4 per moving scene, done.json.
import json, os, subprocess, sys, time
T0 = time.time()
OUT, TMP = "/kaggle/working", "/kaggle/tmp"
os.makedirs(TMP, exist_ok=True)
state = {"drawn": [], "clips": {}, "failed": {}}


def save():
    state["secs"] = round(time.time() - T0)
    json.dump(state, open(os.path.join(OUT, "done.json"), "w"), indent=1)


def start(args, gpus=None):
    env = dict(os.environ)
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    return subprocess.Popen([sys.executable, os.path.join(TMP, "worker.py"), *args], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def finish(p, timeout):
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
        return -1, (out or "")[-1500:] + "\n(over the time limit)"
    return p.returncode, (out or "")[-1500:]


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate", "ftfy",
                "gguf", "peft", "bitsandbytes", "imageio", "imageio-ffmpeg", "spandrel"], check=False)
json.dump(JOBS, open(os.path.join(TMP, "jobs.json"), "w"))
open(os.path.join(TMP, "worker.py"), "w", encoding="utf-8").write(WORKER)

# 1. pictures: half the jobs on each card
names = [j["name"] for j in JOBS]
halves = [h for h in (names[0::2], names[1::2]) if h]
procs = [start(["draw", ",".join(h)], str(g)) for g, h in enumerate(halves)]
for g, p in enumerate(procs):
    code, tail = finish(p, 3600)
    if code != 0:
        state["failed"][f"draw{g}"] = tail
state["drawn"] = [n for n in names if os.path.exists(os.path.join(OUT, n + ".png"))]
state["drawn_s"] = round(time.time() - T0)
save()

# 2. motion, for the jobs that have it and whose picture exists
moving = [j for j in JOBS if j.get("motion") and j["name"] in state["drawn"]]
if moving:
    code, tail = finish(start(["encode"]), 3600)
    state["encoded_s"] = round(time.time() - T0)
    if code != 0:
        state["fatal"] = "text encoder: " + tail
        save()
        raise SystemExit(0)
    save()
    for job in moving:
        i = job["i"]
        if time.time() - T0 > BUDGET:
            state["failed"][str(i)] = "time budget"
            continue
        code, tail = finish(start(["clip", str(i)]), 3600)
        res_path = os.path.join(TMP, f"clip_{i:02d}.json")
        res = json.load(open(res_path)) if os.path.exists(res_path) else {}
        if res.get("ok") and any(os.path.exists(os.path.join(OUT, f"{p}_{i:02d}.mp4")) for p in ("up", "clip")):
            state["clips"][str(i)] = res
        else:
            state["failed"][str(i)] = {"exit": code, "result": res, "log": tail}
        save()
save()
