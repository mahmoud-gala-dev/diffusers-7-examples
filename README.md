# diffusers — سبع أمثلة بسيطة

مكتبة [diffusers](https://github.com/huggingface/diffusers) من Hugging Face هي المكتبة القياسية اللي بتشغّل موديلات توليد الصور والفيديو والصوت (Stable Diffusion وأخواتها) في بايثون بسطرين تلاتة.

الريبو ده فيه سكريبت واحد فيه **سبع أمثلة**، كل مثال دالة مستقلة تناديها بالاسم:

```bash
python diffusers_7_examples.py list          # يعرض الأمثلة ومتطلبات كل واحد
python diffusers_7_examples.py text2img      # يشغّل مثال واحد
python diffusers_7_examples.py all --small   # يشغّل اللي ينفع على CPU بموديل صغير
```

## التركيب

```bash
python -m venv .venv
source .venv/bin/activate          # ويندوز: .venv\Scripts\activate
pip install torch diffusers transformers accelerate safetensors pillow
```

لو عندك كارت شاشة NVIDIA، ركّب torch نسخة CUDA من [هنا](https://pytorch.org/get-started/locally/) — الأمثلة هتستخدمه لوحدها.

## الأمثلة السبعة

| # | الأمر | بيعمل إيه | محتاج |
|---|-------|-----------|-------|
| 1 | `text2img` | نص → صورة | ~1 GB رام بالموديل الصغير، أو ~5 GB VRAM |
| 2 | `img2img` | صورة + وصف → صورة جديدة بنفس التكوين | نفس موديل النص → صورة |
| 3 | `inpaint` | تحديد جزء بالقناع ومسحه أو تغييره والباقي يفضل زي ما هو | موديل inpainting، ~5 GB VRAM |
| 4 | `controlnet` | تحكم في شكل الصورة بحواف أو خطوط أو وضعية جسم | SD 1.5 + ControlNet، ~6 GB VRAM |
| 5 | `upscale` | تكبير ×4 بتفاصيل مرسومة مش بكسل ممدود | موديل x4، ~10 GB VRAM |
| 6 | `video` | 16 فريم متحرك من جملة واحدة (GIF) | SD 1.5 + motion adapter، ~10 GB VRAM |
| 7 | `lora` | تركيب ملف LoRA صغير على موديل كبير (هنا: LCM-LoRA يخلي SD 1.5 يرسم في 4 خطوات) | SD 1.5 + LoRA، ~6 GB VRAM |

الموديلات اللي بيستخدمها السكريبت:

| الاختصار | الموديل | الحجم |
|----------|---------|-------|
| `--small` | `segmind/tiny-sd` | ~1 GB |
| الأساس | `stable-diffusion-v1-5/stable-diffusion-v1-5` | ~5 GB |
| بديل سريع | `stabilityai/sd-turbo` | ~5 GB |

## اللي اتشغّل فعلاً

الجهاز اللي اتجرب عليه: **1 CPU، من غير كارت شاشة، 1.9 GB رام**. التفاصيل الكاملة والصور في [صفحة العرض](https://mahmoud-gala-dev.github.io/diffusers-7-examples/).

## ملاحظات

- النواتج بتتحفظ في مجلد `outputs/`.
- أول تشغيل بينزّل الموديل من Hugging Face (من 1 إلى 5 جيجا حسب المثال)، وبعدها بيشتغل من الكاش.
- لو الرام قليلة: قلل `height` و`width`، وشغّل بموديل `--small`، ولو الموديل ملفات `.bin` بس حوّلها لـ safetensors عشان تتحمّل بالذاكرة الموصولة بالملف.
