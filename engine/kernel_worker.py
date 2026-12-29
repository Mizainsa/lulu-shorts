# One step of the Lulu job on Kaggle's free T4 x2, each in its own Python process so the machine's memory is fully
# freed between steps (a second clip in the same process once killed the machine).
#   python worker.py draw A,B,C    -> /kaggle/working/<name>.png for those jobs (Z-Image-Turbo, one card)
#   python worker.py encode        -> /kaggle/tmp/embeds.pt (the motion model's text encoder)
#   python worker.py clip N        -> /kaggle/working/up_NN.mp4 (1080x1920, 16 fps) and /kaggle/tmp/clip_NN.json
# Pictures: Tongyi-MAI/Z-Image-Turbo (Apache-2.0), 4-bit transformer with bf16 compute (the DiT overflows in fp16
# on a T4). Motion: Wan2.2-I2V-A14B (Apache-2.0) as 4-bit GGUF experts (QuantStack) with the LightX2V 4-step
# Lightning LoRA at 480x832 x 81 frames, then Real-ESRGAN animevideov3 x4.
import gc, json, os, sys, time, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
from PIL import Image

TMP, OUT = "/kaggle/tmp", "/kaggle/working"
JOBS = json.load(open(os.path.join(TMP, "jobs.json")))
ZMODEL = "Tongyi-MAI/Z-Image-Turbo"
BASE = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
GG = "https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/blob/main/{0}Noise/Wan2.2-I2V-A14B-{0}Noise-Q4_K_M.gguf"
LORA = "lightx2v/Wan2.2-Lightning"
LDIR = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/"
UPSCALER = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
TRIES = [(832, 480, 81), (832, 480, 49)]      # height, width, frames


def draw(names):
    from transformers import AutoModel
    from diffusers import ZImagePipeline
    from diffusers.quantizers import PipelineQuantizationConfig
    torch.set_grad_enabled(False)
    todo = [j for j in JOBS if j["name"] in names and not os.path.exists(os.path.join(OUT, j["name"] + ".png"))]
    if not todo:
        return
    tenc = AutoModel.from_pretrained(ZMODEL, subfolder="text_encoder", torch_dtype=torch.float16, device_map="cuda",
                                     low_cpu_mem_usage=True)
    te = ZImagePipeline.from_pretrained(ZMODEL, transformer=None, vae=None, text_encoder=tenc)
    embs = {j["name"]: [t.to(torch.bfloat16) for t in
                        te.encode_prompt(j["image"], device="cuda", do_classifier_free_guidance=False)[0]]
            for j in todo}
    del te, tenc
    gc.collect()
    torch.cuda.empty_cache()
    pq = PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
        components_to_quantize=["transformer"])
    zp = ZImagePipeline.from_pretrained(ZMODEL, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16,
                                        quantization_config=pq).to("cuda")
    for j in todo:
        t = time.time()
        im = zp(prompt_embeds=embs[j["name"]], num_inference_steps=9, guidance_scale=0.0, width=j["w"], height=j["h"],
                generator=torch.Generator("cpu").manual_seed(j["seed"])).images[0]
        lo, hi = im.convert("L").getextrema()
        if hi - lo < 10:      # a blank picture: one more seed
            im = zp(prompt_embeds=embs[j["name"]], num_inference_steps=9, guidance_scale=0.0, width=j["w"],
                    height=j["h"], generator=torch.Generator("cpu").manual_seed(j["seed"] + 7)).images[0]
        im.save(os.path.join(OUT, j["name"] + ".tmp.png"))
        os.replace(os.path.join(OUT, j["name"] + ".tmp.png"), os.path.join(OUT, j["name"] + ".png"))
        print(f"drew {j['name']} in {time.time() - t:.0f}s", flush=True)


def encode():
    from transformers import AutoTokenizer, UMT5EncoderModel
    dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    tok = AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=torch.float16).to(dev)
    embeds = {}
    for job in JOBS:
        if not job.get("motion"):
            continue
        x = tok([job["motion"]], padding="max_length", max_length=512, truncation=True, add_special_tokens=True,
                return_attention_mask=True, return_tensors="pt")
        n = int(x.attention_mask.sum())
        with torch.no_grad():
            h = te(x.input_ids.to(dev), x.attention_mask.to(dev)).last_hidden_state
        e = torch.zeros_like(h)
        e[:, :n] = h[:, :n]
        embeds[job["i"]] = e.to("cpu", torch.float16)
    torch.save(embeds, os.path.join(TMP, "embeds.pt"))


def build():
    from diffusers import AutoencoderKLWan, GGUFQuantizationConfig, WanImageToVideoPipeline, WanTransformer3DModel
    q = GGUFQuantizationConfig(compute_dtype=torch.float16)
    hi = WanTransformer3DModel.from_single_file(GG.format("High"), quantization_config=q, config=BASE,
                                                subfolder="transformer", torch_dtype=torch.float16)
    lo = WanTransformer3DModel.from_single_file(GG.format("Low"), quantization_config=q, config=BASE,
                                                subfolder="transformer_2", torch_dtype=torch.float16)
    vae = AutoencoderKLWan.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.float32)
    p = WanImageToVideoPipeline.from_pretrained(BASE, transformer=hi, transformer_2=lo, vae=vae, text_encoder=None,
                                                tokenizer=None, torch_dtype=torch.float16)
    p.load_lora_weights(LORA, weight_name=LDIR + "high_noise_model.safetensors", adapter_name="light_hi")
    p.load_lora_weights(LORA, weight_name=LDIR + "low_noise_model.safetensors", adapter_name="light_lo",
                        load_into_transformer_2=True)
    p.enable_model_cpu_offload(gpu_id=0)
    p.vae.enable_tiling()
    return p


def upscale(frames, path):
    """frames (F, H, W, 3) in 0..1 -> a 1080x1920 16 fps clip: Real-ESRGAN x4 on the second card, then a lanczos
    resize to 1920 high and a centre crop to 1080 wide."""
    import urllib.request
    import imageio
    import spandrel
    dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    w = os.path.join(TMP, "realesr-animevideov3.pth")
    if not os.path.exists(w):
        urllib.request.urlretrieve(UPSCALER, w)
    net = spandrel.ModelLoader().load_from_file(w).model.eval().half().to(dev)
    writer = imageio.get_writer(path, fps=16, codec="libx264", quality=9, macro_block_size=8, pixelformat="yuv420p")
    with torch.no_grad():
        for k in range(0, len(frames), 4):
            x = torch.from_numpy(np.ascontiguousarray(frames[k:k + 4])).permute(0, 3, 1, 2).half().to(dev)
            y = net(x).clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
            for f in y:
                im = Image.fromarray((f * 255).round().astype(np.uint8))
                s = 1920 / im.height
                im = im.resize((round(im.width * s), 1920), Image.LANCZOS)
                left = (im.width - 1080) // 2
                writer.append_data(np.asarray(im.crop((left, 0, left + 1080, 1920))))
    writer.close()


def clip(i):
    from diffusers.utils import export_to_video
    res = {"i": i, "tries": {}}
    t0 = time.time()
    job = next(j for j in JOBS if j.get("i") == i)
    emb = torch.load(os.path.join(TMP, "embeds.pt"))[i].to("cuda:0", torch.float16)
    src = Image.open(os.path.join(OUT, job["name"] + ".png")).convert("RGB")
    pipe = build()
    res["loaded_s"] = round(time.time() - t0)
    for hgt, wid, frames in TRIES:
        key = f"{wid}x{hgt}x{frames}"
        t = time.time()
        torch.cuda.reset_peak_memory_stats(0)
        try:
            out = pipe(image=src.resize((wid, hgt), Image.LANCZOS), prompt_embeds=emb, height=hgt, width=wid,
                       num_frames=frames, guidance_scale=1.0, guidance_scale_2=1.0, num_inference_steps=4,
                       generator=torch.Generator("cuda:0").manual_seed(4242 + i + job.get("mseed", 0)), output_type="np").frames[0]
            if np.isnan(out).any() or float(np.nanmean(out)) < 0.05:
                raise RuntimeError("blank or broken frames")
            res["made_s"] = round(time.time() - t)
            res["peak_gb"] = round(torch.cuda.max_memory_allocated(0) / 2**30, 1)
            res["size"], res["frames"] = f"{wid}x{hgt}", frames
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
            export_to_video(out, os.path.join(OUT, f"clip_{i:02d}.mp4"), fps=16)
            tu = time.time()
            try:
                upscale(out, os.path.join(OUT, f"up_{i:02d}.mp4"))
                os.remove(os.path.join(OUT, f"clip_{i:02d}.mp4"))
                res["upscaled_s"] = round(time.time() - tu)
            except Exception:
                res["upscale_error"] = traceback.format_exc()[-700:]
            res["ok"] = True
            break
        except torch.cuda.OutOfMemoryError:
            res["tries"][key] = "out of GPU memory"
        except Exception:
            res["tries"][key] = traceback.format_exc()[-700:]
        gc.collect()
        torch.cuda.empty_cache()
    res["secs"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(TMP, f"clip_{i:02d}.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "draw":
        draw(sys.argv[2].split(","))
    elif sys.argv[1] == "encode":
        encode()
    else:
        clip(int(sys.argv[2]))
