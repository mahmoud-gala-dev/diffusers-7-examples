#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
سبع أمثلة بسيطة على مكتبة diffusers (Hugging Face) — كل مثال دالة واحدة تشغّلها بالاسم.

    python diffusers_7_examples.py list          # يعرض الأمثلة ومتطلبات كل واحد
    python diffusers_7_examples.py text2img      # يشغّل مثال واحد
    python diffusers_7_examples.py all --small   # يشغّل اللي ينفع على CPU بموديل صغير

كل النواتج بتتحفظ في مجلد outputs/.

ملاحظة: --small بيستخدم موديل صغير (segmind/tiny-sd، حوالي 1 GB) يشتغل على CPU.
من غير --small الأمثلة بتستخدم الموديلات الكاملة (SD 1.5 / SD-Turbo) ودي محتاجة كارت شاشة.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs"))

# ---------------------------------------------------------------------------
# الموديلات
# ---------------------------------------------------------------------------
TINY = "segmind/tiny-sd"                                     # ~1 GB  — يشتغل على CPU
SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"          # ~5 GB  — الأساس لكل الأمثلة المتقدمة
SD15_INPAINT = "stable-diffusion-v1-5/stable-diffusion-inpainting"  # ~5 GB
TURBO = "stabilityai/sd-turbo"                               # ~5 GB  — صورة في 1-4 خطوات
CONTROLNET_CANNY = "lllyasviel/sd-controlnet-canny"          # ~1.5 GB
UPSCALER = "stabilityai/stable-diffusion-x4-upscaler"        # ~10 GB
MOTION_ADAPTER = "guoyww/animatediff-motion-adapter-v1-5-2"  # ~1.7 GB (فيديو قصير)
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"              # ~135 MB (يسرّع SD 1.5)


# ---------------------------------------------------------------------------
# أدوات مساعدة
# ---------------------------------------------------------------------------
def torch():
    import torch as _t

    return _t


def device_and_dtype():
    """كارت شاشة لو موجود، وإلا CPU بـ float32."""
    t = torch()
    if t.cuda.is_available():
        return "cuda", t.float16
    t.set_num_threads(1)          # على CPU: خيط واحد بيقلل الرام المستهلكة
    return "cpu", t.float32


def say(msg: str) -> None:
    print(f"[diffusers] {msg}", flush=True)


def save(image, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    image.save(path)
    say(f"اتحفظت: {path}")
    return path


def timed(fn, *a, **kw):
    start = time.time()
    out = fn(*a, **kw)
    return out, round(time.time() - start, 1)


# ---------------------------------------------------------------------------
# 1) نص → صورة
# ---------------------------------------------------------------------------
def text2img(small: bool = False, size: int = 512) -> Path:
    """
    نص → صورة. الأساس اللي كل حاجة تانية بتتبني عليه.
    محتاج: ~1 GB رام للموديل الصغير (CPU مقبول)، ~5 GB VRAM للموديل الكامل.
    """
    from diffusers import AutoPipelineForText2Image

    dev, dtype = device_and_dtype()
    model = TINY if small else TURBO
    steps = 4 if small else 2
    say(f"text2img | موديل: {model} | جهاز: {dev} | خطوات: {steps}")

    pipe = AutoPipelineForText2Image.from_pretrained(model, torch_dtype=dtype, safety_checker=None)
    pipe = pipe.to(dev)
    pipe.enable_attention_slicing()          # بيقلل الرام على حساب السرعة

    prompt = "a small coffee shop on a Cairo street at sunset, warm light, photo"
    if dev == "cpu":
        # على CPU الرام بتكون ضيقة: بنحسب وصف النص الأول، وبعدين نشيل الـ text encoder
        # من الذاكرة قبل ما نبدأ الرسم. على كارت الشاشة مش محتاجين الحركة دي.
        embeds, _ = pipe.encode_prompt(prompt, device=dev, num_images_per_prompt=1,
                                       do_classifier_free_guidance=False)
        pipe.text_encoder = None
        import gc

        gc.collect()
        image, secs = timed(
            lambda: pipe(prompt_embeds=embeds, num_inference_steps=steps, guidance_scale=0.0,
                         height=size, width=size).images[0]
        )
    else:
        image, secs = timed(
            lambda: pipe(prompt, num_inference_steps=steps, guidance_scale=0.0,
                         height=size, width=size).images[0]
        )
    say(f"خلصت في {secs} ثانية")
    return save(image, "01-text2img.png")


# ---------------------------------------------------------------------------
# 2) صورة → صورة (إعادة رسم)
# ---------------------------------------------------------------------------
def img2img(small: bool = False) -> Path:
    """
    صورة → صورة: بتدي صورة موجودة وتوصف تغيير، الموديل بيرسمها من جديد بنفس التكوين.
    strength بيحدد قد إيه يغيّر (0.3 لمسة خفيفة، 0.8 تغيير كبير).
    محتاج: نفس موديل النص → صورة.
    """
    from diffusers import AutoPipelineForImage2Image
    from PIL import Image

    dev, dtype = device_and_dtype()
    model = TINY if small else TURBO
    say(f"img2img | موديل: {model} | جهاز: {dev}")

    source = OUT_DIR / "01-text2img.png"
    if not source.exists():
        say("مفيش صورة مصدر، بشغّل text2img الأول")
        text2img(small=small)

    pipe = AutoPipelineForImage2Image.from_pretrained(model, torch_dtype=dtype, safety_checker=None)
    pipe = pipe.to(dev)

    init = Image.open(source).convert("RGB").resize((512, 512))
    image, secs = timed(
        lambda: pipe(
            "the same coffee shop at night, neon lights, rain",
            image=init,
            strength=0.6,
            num_inference_steps=4,
            guidance_scale=0.0,
        ).images[0]
    )
    say(f"خلصت في {secs} ثانية")
    return save(image, "02-img2img.png")


# ---------------------------------------------------------------------------
# 3) ترميم / مسح جزء (inpainting)
# ---------------------------------------------------------------------------
def inpaint(small: bool = False) -> Path:
    """
    inpainting: بتحدد منطقة بالقناع (أبيض = غيّرها) والموديل بيرسم مكانها حاجة جديدة
    والباقي يفضل زي ما هو. مفيد لمسح حاجة من صورة أو تغيير جزء.
    محتاج: موديل inpainting متخصص — ~5 GB VRAM. مش بيشتغل بالموديل الصغير.
    """
    from diffusers import AutoPipelineForInpainting
    from PIL import Image, ImageDraw

    dev, dtype = device_and_dtype()
    say(f"inpaint | موديل: {SD15_INPAINT} | جهاز: {dev}")
    if small:
        say("تحذير: --small مش مدعوم هنا، المثال بيستخدم موديل inpainting الكامل")

    base = Image.new("RGB", (512, 512), (235, 235, 235))
    draw = ImageDraw.Draw(base)
    draw.rectangle([60, 180, 220, 340], fill=(40, 90, 160))       # الشكل اللي هنغيّره
    draw.text((300, 60), "keep this text", fill=(0, 0, 0))

    mask = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(mask).rectangle([60, 180, 220, 340], fill=255)  # الأبيض = المنطقة المطلوبة

    pipe = AutoPipelineForInpainting.from_pretrained(SD15_INPAINT, torch_dtype=dtype, safety_checker=None)
    pipe = pipe.to(dev)
    image, secs = timed(
        lambda: pipe(
            prompt="a red ceramic vase with flowers",
            image=base,
            mask_image=mask,
            num_inference_steps=20,
            guidance_scale=7.5,
        ).images[0]
    )
    say(f"خلصت في {secs} ثانية")
    return save(image, "03-inpaint.png")


# ---------------------------------------------------------------------------
# 4) ControlNet (تحكم في الشكل بخطوط أو عمق)
# ---------------------------------------------------------------------------
def controlnet(small: bool = False) -> Path:
    """
    ControlNet: بدل ما توصف بالكلام بس، بتدي الموديل صورة خطوط/حواف/وضعية جسم،
    وهو يلتزم بشكلها. مفيد للتصميم المعماري والـ pose.
    محتاج: SD 1.5 + ControlNet — حوالي 6 GB VRAM.
    """
    from diffusers import AutoPipelineForText2Image, ControlNetModel
    from PIL import Image, ImageFilter

    dev, dtype = device_and_dtype()
    say(f"controlnet | موديل: {SD15} + canny | جهاز: {dev}")
    if small:
        say("تحذير: --small مش مدعوم هنا، ControlNet محتاج SD 1.5")

    # صورة تحكم بسيطة: مربع وجواه دايرة (المفروض الموديل يلتزم بالحواف دي)
    control = Image.new("RGB", (512, 512), "white")
    from PIL import ImageDraw

    d = ImageDraw.Draw(control)
    d.rectangle([80, 80, 430, 430], outline="black", width=6)
    d.ellipse([180, 180, 330, 330], outline="black", width=6)
    control = control.filter(ImageFilter.FIND_EDGES).convert("RGB")

    cn = ControlNetModel.from_pretrained(CONTROLNET_CANNY, torch_dtype=dtype)
    pipe = AutoPipelineForText2Image.from_pretrained(
        SD15, controlnet=cn, torch_dtype=dtype, safety_checker=None
    ).to(dev)
    image, secs = timed(
        lambda: pipe(
            "a modern logo, dark background, glowing gold lines",
            image=control,
            num_inference_steps=20,
            guidance_scale=7.5,
        ).images[0]
    )
    say(f"خلصت في {secs} ثانية")
    return save(image, "04-controlnet.png")


# ---------------------------------------------------------------------------
# 5) تكبير صورة (upscale ×4)
# ---------------------------------------------------------------------------
def upscale(small: bool = False) -> Path:
    """
    تكبير ×4 لصورة صغيرة (128 → 512) بتفاصيل مرسومة، مش تكبير بكسل.
    محتاج: موديل x4 upscaler — حوالي 10 GB VRAM، ومحتاج رام كتير.
    """
    from diffusers import StableDiffusionUpscalePipeline
    from PIL import Image

    dev, dtype = device_and_dtype()
    say(f"upscale | موديل: {UPSCALER} | جهاز: {dev}")
    if small:
        say("تحذير: --small مش مدعوم هنا، الموديل ده كبير ومحتاج كارت شاشة")

    low = Image.new("RGB", (128, 128), (120, 90, 60))
    pipe = StableDiffusionUpscalePipeline.from_pretrained(UPSCALER, torch_dtype=dtype)
    pipe = pipe.to(dev)
    image, secs = timed(
        lambda: pipe(prompt="a detailed oil painting", image=low, num_inference_steps=20).images[0]
    )
    say(f"خلصت في {secs} ثانية")
    return save(image, "05-upscale.png")


# ---------------------------------------------------------------------------
# 6) فيديو قصير من نص (AnimateDiff)
# ---------------------------------------------------------------------------
def video(small: bool = False) -> Path:
    """
    فيديو قصير من نص: 16 فريم متحركين من نفس الجملة، بيتحفظ GIF.
    محتاج: SD 1.5 + motion adapter — حوالي 8-10 GB VRAM. على CPU بطيء جدًا.
    """
    from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler
    from diffusers.utils import export_to_gif

    dev, dtype = device_and_dtype()
    say(f"video | موديل: {SD15} + animatediff | جهاز: {dev}")
    if small:
        say("تحذير: --small مش مدعوم هنا، الفيديو محتاج SD 1.5 + motion adapter")

    adapter = MotionAdapter.from_pretrained(MOTION_ADAPTER, torch_dtype=dtype)
    pipe = AnimateDiffPipeline.from_pretrained(SD15, motion_adapter=adapter, torch_dtype=dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear", clip_sample=False)
    pipe = pipe.to(dev)
    frames, secs = timed(
        lambda: pipe(
            prompt="a paper boat floating on a calm river, cinematic",
            num_frames=16,
            num_inference_steps=25,
            guidance_scale=7.5,
        ).frames[0]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "06-video.gif"
    export_to_gif(frames, str(path))
    say(f"خلصت في {secs} ثانية → {path}")
    return path


# ---------------------------------------------------------------------------
# 7) LoRA: تركيب أسلوب صغير على موديل موجود
# ---------------------------------------------------------------------------
def lora(small: bool = False) -> Path:
    """
    LoRA: ملف صغير (ميجابايتات) بيتحط على موديل كبير ويغيّر أسلوبه أو يخليه أسرع.
    المثال هنا بيحط LCM-LoRA اللي بيخلي SD 1.5 يرسم في 4 خطوات بدل 25.
    محتاج: SD 1.5 + ملف LoRA — حوالي 6 GB VRAM.
    """
    from diffusers import AutoPipelineForText2Image, LCMScheduler

    dev, dtype = device_and_dtype()
    say(f"lora | موديل: {SD15} + lcm-lora | جهاز: {dev}")
    if small:
        say("تحذير: --small مش مدعوم هنا، LoRA هنا معمول لـ SD 1.5")

    pipe = AutoPipelineForText2Image.from_pretrained(SD15, torch_dtype=dtype, safety_checker=None).to(dev)
    pipe.load_lora_weights(LCM_LORA)
    pipe.fuse_lora()
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

    prompt = "a lighthouse on a cliff, stormy sea, dramatic sky, oil painting"
    image, secs = timed(
        lambda: pipe(prompt, num_inference_steps=4, guidance_scale=1.0).images[0]
    )
    say(f"خلصت في {secs} ثانية (4 خطوات بس بفضل الـ LoRA)")
    return save(image, "07-lora.png")


# ---------------------------------------------------------------------------
# التشغيل
# ---------------------------------------------------------------------------
EXAMPLES = {
    "text2img": (text2img, "نص → صورة"),
    "img2img": (img2img, "صورة → صورة"),
    "inpaint": (inpaint, "ترميم جزء من صورة"),
    "controlnet": (controlnet, "تحكم بالشكل بخطوط"),
    "upscale": (upscale, "تكبير ×4"),
    "video": (video, "فيديو قصير من نص"),
    "lora": (lora, "تركيب LoRA على موديل"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="سبع أمثلة على diffusers")
    parser.add_argument("name", nargs="?", default="list", help="اسم المثال أو all أو list")
    parser.add_argument("--small", action="store_true", help="استخدم موديل صغير يشتغل على CPU")
    parser.add_argument("--size", type=int, default=0,
                        help="مقاس الصورة (افتراضي 512، و256 مع --small على CPU)")
    args = parser.parse_args()

    if args.name == "list":
        print("الأمثلة المتاحة:\n")
        for i, (key, (fn, title)) in enumerate(EXAMPLES.items(), 1):
            needs = (fn.__doc__ or "").strip().splitlines()
            print(f"{i}. {key:11s} {title}")
            for line in needs[-1:]:
                print(f"   {line.strip()}")
        print("\nمثال: python diffusers_7_examples.py text2img --small")
        return 0

    if args.name == "all":
        for key, (fn, _) in EXAMPLES.items():
            print(f"\n===== {key} =====")
            try:
                fn(small=args.small)
            except Exception as exc:  # مثال واحد يفشل مايوقفش الباقي
                print(f"[diffusers] {key} فشل: {type(exc).__name__}: {exc}")
        return 0

    if args.name not in EXAMPLES:
        print(f"مفيش مثال بالاسم ده. المتاح: {', '.join(EXAMPLES)}")
        return 2

    fn, _ = EXAMPLES[args.name]
    if args.name == "text2img":
        size = args.size or (256 if (args.small and not torch().cuda.is_available()) else 512)
        fn(small=args.small, size=size)
    else:
        fn(small=args.small)
    return 0


if __name__ == "__main__":
    sys.exit(main())
