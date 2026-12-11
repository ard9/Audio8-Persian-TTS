<div dir="rtl">

# Audio8-Persian-TTS 🎙️

**فاین‌تیون مدل [Audio8 TTS](https://github.com/Edge0-AI/Audio8_TTS) برای زبان فارسی.** Audio8 یک مدل چندزبانه‌ی تبدیل متن به گفتار با ۰.۶ میلیارد پارامتر و قابلیت کلون صداست که به‌طور رسمی از فارسی پشتیبانی نمی‌کند.

تا جایی که می‌دانیم (بررسی‌شده در مهر ۱۴۰۵)، این **اولین نسخه‌ی عمومی فارسیِ Audio8 TTS** است و با سخت‌افزار رایگان یا کم‌هزینه‌ی Google Colab آموزش دیده است.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ard9/Audio8-Persian-TTS/blob/main/notebooks/Audio8_Persian_Finetune.ipynb)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Audio8--TTS--Persian-yellow)](https://huggingface.co/ArminRahimi/Audio8-TTS-Persian)

[English](README.md)

## 🔊 نمونه صداها

نمونه‌ها (قبل از آموزش، بعد از آموزش، کلون صدا و روند پیشرفت در هر چک‌پوینت) در جدول [README انگلیسی](README.md#-samples) و پوشه‌ی [samples](samples) هستند. هیچ نمونه‌ای دست‌چین نشده.

## 📊 نتایج (نسخه‌ی ۰.۲)

| | مقدار |
|---|---|
| داده‌ی آموزش | Mana-TTS + GPTInformal: **حدود ۷۷ ساعت صدا** (حدود ۵۵٫۵ هزار جمله) بعد از فیلتر کیفیت |
| تعداد قدم / epoch | ۷۰۰۰ / ۲ |
| GPU | یک T4 در Colab، در چند جلسه که هر بار از چک‌پوینت روی Hugging Face ادامه پیدا کرد |
| eval loss | ۸٫۰۰۵ در قدم ۷۰۰۰؛ بهترین ۷٫۹۸۳ در قدم ۶۰۰۰ (نسخه‌ی ۰.۱: ۸٫۸۰؛ مجموعه‌ی ارزیابی یکی نیست) |
| کیفیت شنیداری | گفتار فارسی قابل فهم؛ لحن هنوز کمی رباتیک است |
| CER (تبدیل صدای تولیدشده به متن با Whisper) | هنوز اندازه‌گیری نشده |
| MOS (طبیعی بودن؛ ۱۰ شنونده، ۲۰ جمله‌ی خارج از داده‌ی آموزش) | **۳٫۳۲ ± ۰٫۱۲** (صدای اصلی: ۴٫۷۹) |

## 🚀 شروع سریع

1. روی دکمه‌ی **Open in Colab** بزنید.
2. از منوی **Runtime → Change runtime type** یک GPU انتخاب کنید (L4 یا A100 پیشنهاد می‌شود؛ T4 رایگان کندتر است).
3. یک توکن **write** در Hugging Face بسازید و در پنل 🔑 Secrets در Colab با نام `HF_TOKEN` ذخیره کنید.
4. سلول تنظیمات را نگاه کنید (`HF_USERNAME`) و **Runtime → Run all** را بزنید.
5. اگر جلسه تمام شد، دوباره **Run all** بزنید، روی همان سیستم یا هر سیستم دیگر (Colab یا Kaggle). داده و چک‌پوینت‌ها روی Hugging Face ذخیره شده‌اند و آموزش ادامه پیدا می‌کند.

## 🔧 روش کار

- **داده فقط یک بار آماده می‌شود:** هر بخش دیتاست دانلود، به کدهای کدک Audio8 تبدیل و روی Hugging Face ذخیره می‌شود (کل ۱۱۴ ساعت Mana کمتر از ۳۰۰ مگابایت).
- **چک‌پوینت‌ها روی یک مخزن خصوصی Hugging Face:** فقط جدیدترین نگه داشته می‌شود و از هر سیستمی می‌شود آموزش را ادامه داد.
- **کلون صدا به فارسی:** داده‌ی Mana بیشتر بدون صدای مرجع آموزش می‌بیند (صدای پیش‌فرض مدل، گوینده‌ی Mana است). داده‌ی GPTInformal همیشه با یک صدای مرجع از همان گوینده آموزش می‌بیند تا مدل کلون صدا را به فارسی یاد بگیرد.
- **مقاوم در برابر قطعی Colab:** چک‌پوینت‌های ناقص تشخیص داده و کنار گذاشته می‌شوند.
- **رفع مشکلات اسکریپت اصلی:** فایل DeepSpeed موجود نیست، gradient checkpointing در مدل پیاده نشده، loss در gradient accumulation نرمال نمی‌شود و وزن‌ها با bf16 خالص آموزش می‌بینند. جزئیات در [README انگلیسی](README.md#fixes-to-the-upstream-sft-pipeline).

## ⚠️ محدودیت‌ها

- **داده:** نسخه‌ی ۰.۲ از حدود ۷۷ ساعت صدا (Mana-TTS + GPTInformal) استفاده می‌کند. Mana-TTS عملاً **یک گوینده** است و GPTInformal گوینده‌ی دوم را اضافه می‌کند. لحن هنوز کمی رباتیک است. تنوع لحن و صدا محدود است و کلون صدای افراد ناآشنا ضعیف‌تر از زبان‌های اصلی Audio8 است.
- **سخت‌افزار:** یک T4 در Colab (۷۰۰۰ قدم، ۲ epoch). آموزش طولانی‌تر و جست‌وجوی هایپرپارامتر با این بودجه ممکن نبود.
- **بدون تبدیل نویسه به واج (G2P):** خط فارسی مصوت‌های کوتاه را نمی‌نویسد، پس مدل تلفظ را از داده یاد می‌گیرد. کلمات هم‌نویسه (مثل کُرد / کَرد)، کسره‌ی اضافه و کلمات نادر ممکن است اشتباه خوانده شوند.
- **پوشش متن:** اعداد به حروف تبدیل می‌شوند، ولی تاریخ، اختصارها و کلمات انگلیسی وسط متن به‌طور خاص پردازش نمی‌شوند.
- **مدل پایه:** Audio8 نسخه‌ی Preview است و فارسی در پیش‌آموزش آن نبوده.
- **ارزیابی:** یک آزمون MOS کوچک (۱۰ شنونده، ۲۰ تا ۳۰ جمله برای هر سیستم) انجام شده؛ سنجش خودکار قابل‌فهم بودن (CER) هنوز انجام نشده.

## 🛡️ استفاده‌ی مسئولانه

این مدل می‌تواند صدای افراد را تقلید کند. فقط با رضایت صریح صاحب صدا آن را کلون کنید و صدای مصنوعی را به‌وضوح اعلام کنید. استفاده برای جعل هویت، کلاهبرداری یا انتشار اطلاعات نادرست ممنوع است.

## 🟢 کردی سورانی

یک نوت‌بوک جدا برای کردی سورانی هم هست: [`notebooks/Audio8_Kurdish_Sorani_Finetune.ipynb`](notebooks/Audio8_Kurdish_Sorani_Finetune.ipynb). داده‌اش [central-kurdish-tts4all](https://huggingface.co/datasets/aranemini/central-kurdish-tts4all) است: حدود ۳۵ ساعت گفتار خوانده‌شده از ۳ گوینده.

- **نقطه‌ی شروع:** پیش‌فرض `INIT_MODEL = "base"` است و از Audio8 اصلی شروع می‌کند؛ با `"persian"` از مدل فارسی شروع می‌شود. برای هر کدام `RUN_NAME` جدا بگذارید. در دو اجرای هم‌شرایط (۳ epoch)، شروع از Audio8 بهتر بود: MOS **۳٫۱۴ ± ۰٫۱۰** در برابر ۲٫۷۸ ± ۰٫۱۰ (صدای اصلی ۴٫۷۱؛ ۱۰ شنونده‌ی کردزبان، ۳۰ جمله) و eval loss ۷٫۹۰۶ در برابر ۷٫۹۵۳. شروع از فارسی در چک‌پوینت‌های اول لهجه‌ی فارسی هم داشت.
- **مدل‌های منتشرشده:** [ArminRahimi/Audio8-TTS-Kurdish-Sorani](https://huggingface.co/ArminRahimi/Audio8-TTS-Kurdish-Sorani): شاخه‌ی `main` از Audio8 (پیشنهادی) و شاخه‌ی `from-persian` از مدل فارسی؛ هر دو چک‌پوینت نهایی (۳ epoch، ۳۲۶۱ قدم، یک T4).
- **متن:** تابع `normalize_ckb` حروف سورانی (ە ڕ ڵ ۆ ێ ڤ) را نگه می‌دارد و اعداد را به کردی می‌نویسد.
- **⚠️ غیرتجاری:** مجوز دیتاست CC BY-NC-ND 4.0 است. داده‌ی آماده‌شده در مخزن **خصوصی** می‌ماند و مدل فقط برای استفاده‌ی غیرتجاری (CC BY-NC 4.0) منتشر می‌شود.

## 🙏 قدردانی و منابع

- **Audio8 TTS** (مدل پایه، Apache-2.0): [GitHub](https://github.com/Edge0-AI/Audio8_TTS) · [Hugging Face](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b)
- **Fish Speech** (معماری DualAR): [GitHub](https://github.com/fishaudio/fish-speech)
- **Mana-TTS** (۱۱۴ ساعت، CC0، از ماهنامه‌ی «نسل مانا» جامعه‌ی نابینایان ایران): [دیتاست](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS) · [مقاله](https://aclanthology.org/2025.naacl-long.464/)
- **GPTInformal-Persian** (۶ ساعت، CC0): [دیتاست](https://huggingface.co/datasets/MahtaFetrat/GPTInformal-Persian)
- **central-kurdish-tts4all** (حدود ۳۵ ساعت کردی سورانی، CC BY-NC-ND 4.0): [دیتاست](https://huggingface.co/datasets/aranemini/central-kurdish-tts4all)

این کار در مقاله‌ی «Teaching a Compact Codec Language Model New Languages on a Single Free GPU: Persian and Central Kurdish Adaptations of Audio8 TTS» (آرمین رحیمی دره‌باغ و تناز یاری، ۲۰۲۶) شرح داده شده است: [doi.org/10.20944/preprints202612.0891.v1](https://doi.org/10.20944/preprints202612.0891.v1) برای ارجاع (citation) به [README انگلیسی](README.md#-citation) مراجعه کنید.

## 📄 مجوز

کد این مخزن: [Apache 2.0](LICENSE). وزن‌های فاین‌تیون‌شده مشتق از Audio8 TTS هستند؛ [NOTICE](NOTICE) را ببینید.

</div>
