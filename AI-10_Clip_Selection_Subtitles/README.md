# AI-10 — انتخاب کلیپ و ساخت زیرنویس قابل تحویل

پیاده‌سازی کامل تمرین `AI-10 / AL ROWADS` با **Python 3 و فقط کتابخانه‌ی استاندارد** (بدون وابستگی خارجی، بدون کلید API و بدون سرویس بیرونی).

> **نکته درباره‌ی داده:** بسته‌ی اصلی تمرین در دسترس نبود؛ یک نمونه‌ی ساختگی ۱۶۹ ثانیه‌ای با ۲۸ قطعه‌ی رونویسی، ۲ سفارش تدوین (`B1`,`B2`) و ۵ موضوع اسلاید ساخته شد (`make_sample.py`). کد به شناسه‌ها وابسته نیست و با ورودی واقعی با همین ساختار کار می‌کند. تصمیم‌های گزارش‌شده فقط روی داده‌ی ساختگی و `public.json` محلی اعتبارسنجی شده‌اند.

## ساختار پوشه

```
AI-10_Clip_Selection_Subtitles/
├── solution.py                 # برنامه اصلی (CLI + پنجره‌سازی + امتیاز هیبریدی + بهینه‌سازی + SRT)
├── semantic.py                 # TF-IDF + طبقه‌بند Multinomial Naive Bayes + baseline کلیدواژه‌ای
├── semantic_eval.py            # ارزیابی ۸ نمونه‌ی برچسب‌خورده در برابر baseline
├── semantic_eval_results.json  # خروجی عددی ارزیابی
├── make_sample.py              # سازنده داده ساختگی (input.json و public.json)
├── input.json                  # ورودی نمونه: ۱۶۹ ثانیه، ۲۸ قطعه، ۳ بازه ممنوع، ۳ صدای هنرجو
├── public.json                 # {"decisions": {"B1": "ready", "B2": "ready"}}
├── output.json                 # خروجی نمونه تولیدشده
├── B1.srt                      # زیرنویس نمونه B1 (از صفر، ۴ سطر)
├── B2.srt                      # زیرنویس نمونه B2 (از صفر، ۳ سطر)
├── check.py                    # بررسی محلی: python check.py output.json public.json
├── tests/test_solution.py      # ۵ تست خودکار (unittest)
├── requirements.txt            # خالی (بدون وابستگی)
├── README.md
└── REPORT.md                   # گزارش مقایسه‌ی روش معنایی، دقت و تحلیل خطا
```

## نصب و اجرا

نیازمندی: Python 3.10 یا بالاتر؛ بدون کتابخانه‌ی جانبی (`requirements.txt` خالی است).

```bash
# اجرای برنامه (فایل‌های <brief_id>.srt کنار output.json ساخته می‌شوند)
python solution.py --input input.json --output output.json

# بررسی خروجی نمونه در برابر برچسب‌های عمومی
python check.py output.json public.json

# اجرای تست‌ها
python -m unittest discover -s tests -v

# بازتولید داده نمونه و ارزیابی معنایی (اختیاری)
python make_sample.py
python semantic_eval.py
```

خروجی مورد انتظار در نمونه:

- `solution.py`: `Wrote output.json (2 briefs: {'ready': 2}); subtitles in .`
- `check.py`: `public decisions: 2/2 matched` و `RESULT: PASS (2 decisions verified)`
- تست‌ها: `Ran 5 tests ... OK`
- ارزیابی معنایی: hybrid و Naive Bayes `8/8`، TF-IDF خام `7/8`، baseline کلیدواژه‌ای `6/8` (جزئیات در `REPORT.md`).

در صورت نیاز می‌توان پوشه‌ی زیرنویس را جدا کرد: `--subtitle-dir <dir>`.

## ورودی (input.json)

```json
{
  "media": { "id": "CLASS-169", "duration": 169.0 },
  "segments": [
    { "id": "S01", "start": 0.0, "end": 6.0, "text": "متن اصلی قطعه ..." }
  ],
  "forbidden_intervals": [
    { "id": "X1", "start": 40.0, "end": 43.0, "reason": "عدم رضایت انتشار" }
  ],
  "student_voice_intervals": [
    { "id": "N1", "start": 33.0, "end": 35.0, "reason": "صدای هنرجو" }
  ],
  "syllabus": [
    {
      "topic_id": "T1",
      "title": "بیش‌برازش و منظم‌سازی",
      "problem": "مسئله ...",
      "solution": "راهکار ...",
      "keywords": ["بیش‌برازش", "L2", "Dropout"]
    }
  ],
  "briefs": [
    { "id": "B1", "title": "کنترل بیش‌برازش", "request": "متن سفارش تدوین ..." }
  ]
}
```

واحدها:
- زمان‌ها بر حسب **ثانیه (اعشاری)** هستند.
- همه‌ی بازه‌ها **نیم‌باز `[start, end)`** هستند؛ تماس مرزی (مثلاً پایان پنجره دقیقاً برابر شروع بازه ممنوع) مجاز است.
- پنجره‌های معتبر: طول **۲۰ تا ۳۰ ثانیه شامل هر دو کران**، ساخته‌شده از **قطعات کامل متوالی** (مرز پنجره = شروع قطعه اول و پایان قطعه آخر).
- زمان فایل‌های SRT **محلی و از صفر** است، نه زمان مطلق ویدئو.

## خروجی (output.json)

نمونه‌ی خلاصه‌شده‌ی مقادیر واقعی `output.json`:

```json
{
  "decisions": { "B1": "ready", "B2": "ready" },
  "details": {
    "schema_version": "ai10-output-v1",
    "units": { "time": "seconds; half-open [start, end)", "subtitle_time": "local HH:MM:SS,mmm" },
    "semantic_method": {
      "method": "hybrid semantic relevance: TF-IDF ... + Multinomial Naive Bayes topic classifier; deterministic thresholds, interval rules and overlap checks",
      "ml_classifier": {
        "type": "MultinomialNaiveBayes",
        "alpha": 1.0,
        "features": "char 3-grams + word unigrams/bigrams",
        "trained_on": "syllabus topic texts (title + problem + solution + keywords); labels = topic_id",
        "training_mode": "fit at runtime on the input syllabus; no fixed/precomputed topic predictions",
        "vocabulary_size": 794
      },
      "brief_topic_formula": "0.5 * cosine(brief, topic) + 0.5 * nb_confidence(topic | brief)",
      "window_formula": "0.45 * cosine(brief, window) + 0.30 * cosine(topic, window) + 0.25 * nb_confidence(topic | window)",
      "weights": { "topic_cosine": 0.5, "topic_nb": 0.5, "brief_window": 0.45, "topic_window": 0.3, "window_nb": 0.25 },
      "thresholds": {
        "min_topic_similarity": 0.1, "min_topic_nb_confidence": 0.2,
        "min_topic_window_similarity": 0.08, "min_window_nb_confidence": 0.2,
        "min_semantic_score": 0.28
      },
      "window_limits": { "min_duration": 20.0, "max_duration": 30.0, "boundary_contact_allowed": true }
    },
    "media": { "id": "CLASS-169", "duration": 169.0, "segment_count": 28 },
    "window_search": {
      "total_built": 36, "valid_count": 14, "invalid_count": 22,
      "windows": [
        { "window_id": "W13-15", "segment_ids": ["S13", "S14", "S15"],
          "start": 75.0, "end": 95.0, "duration": 20.0, "valid": true, "invalid_reasons": [] }
      ]
    },
    "syllabus_topics": [ { "topic_id": "T1", "title": "..." } ],
    "summary": {
      "brief_count": 2, "ready_count": 2, "unavailable_count": 0,
      "served_count": 2, "total_semantic_score": 0.991496,
      "eligible_window_counts": { "B1": 7, "B2": 3 },
      "overlap_free": true, "distinct_topics": true,
      "objective_order": ["max_serviceable_brief_count", "max_sum_semantic_score"]
    },
    "optimization": { "...": "..." },
    "briefs": {
      "B2": {
        "brief_id": "B2", "decision": "ready", "reasons": [], "reason_fa": null,
        "matched_topic": {
          "topic_id": "T2", "title": "ارزیابی مدل در داده نامتوازن",
          "similarity": 0.475431, "nb_posterior": 1.0, "nb_confidence": 1.0,
          "selection_score": 0.737716
        },
        "topic_confidence": 0.737716,
        "topic_cosine_similarity": 0.475431,
        "topic_nb_confidence": 1.0,
        "selection": {
          "window_id": "W13-15", "segment_ids": ["S13", "S14", "S15"],
          "start": 75.0, "end": 95.0, "duration": 20.0,
          "topic": { "topic_id": "T2", "title": "ارزیابی مدل در داده نامتوازن" },
          "brief_window_similarity": 0.238543,
          "topic_window_similarity": 0.374046,
          "window_nb_posterior": 1.0,
          "window_nb_confidence": 1.0,
          "semantic_score": 0.469558,
          "reason_fa": "پنجره W13-15 (20.0 ثانیه) معتبر است ...",
          "rejected_rival": {
            "window_id": "W15-18", "start": 88.0, "end": 113.0, "duration": 25.0, "valid": false,
            "semantic_score": 0.489164,
            "reason_code": "invalid_forbidden_or_voice_contact",
            "reason_fa": "پنجره نامعتبر است: برخورد با صدای هنرجو N2 [95.0, 97.0)"
          },
          "caption": "شاهد از S13 تا S15: «...»؛ موضوع: ... برای سفارش «...».",
          "caption_word_count": 30, "caption_max_words": 35,
          "subtitle_file": "B2.srt", "subtitle_cue_count": 3,
          "subtitle_validation": { "ok": true, "errors": [], "checks": { "cue_count_equals_segment_count": true, "...": true } }
        }
      }
    }
  }
}
```

برای `B1`: پنجره‌ی `W18-21` از قطعات `S18`–`S21`، بازه‌ی `[107.5, 129.5)` با طول `22.0` ثانیه، موضوع `T1` با `topic_confidence=0.658349` (`cosine=0.316698`، `nb_confidence=1.0`) و `semantic_score=0.521938` انتخاب شده است؛ رقیب ردشده `W18-22` (`[107.5, 135.5)`، معتبر، امتیاز `0.506605`) به علت امتیاز پایین‌تر رد شد. `W15-18` رقیب `B2` با وجود امتیاز خام بالاتر (`0.489164` در برابر `0.469558`) نامعتبر است، چون با صدای هنرجو `N2 [95,97)` هم‌پوشانی دارد.

## قواعد تصمیم و کد

1. **ساخت پنجره‌ها:** همه‌ی برش‌های متوالی قطعات با طول `20 <= duration <= 30` ساخته می‌شوند (نمونه: ۳۶ پنجره؛ ۱۴ معتبر، ۲۲ نامعتبر). پنجره‌ای که حداقل هم‌پوشانی مثبت با `forbidden_intervals` یا `student_voice_intervals` داشته باشد نامعتبر است؛ تماس مرزی مجاز است (`max(start) < min(end)` با تلورانس).
2. **تطبیق معنایی (هیبریدی):**
   - **موضوع:** برای هر سفارش، موضوع اسلایدی با بیشترین `0.50 × cosine(brief, topic) + 0.50 × NB-confidence(topic | brief)` انتخاب می‌شود، مشروط به `cosine >= 0.10` و `NB-confidence >= 0.20`.
   - **امتیاز پنجره:** برای هر پنجره‌ی معتبر `score = 0.45 × cosine(brief, window) + 0.30 × cosine(topic, window) + 0.25 × NB-confidence(topic | window)`.
   - **شرط پذیرش:** `topic_window_sim >= 0.08`، `NB-confidence(topic | window) >= 0.20` و `score >= 0.28`.
3. **بهینه‌سازی:** ترتیب اولویت اهداف: (۱) بیشینه‌کردن تعداد سفارش‌های قابل تأمین، (۲) بیشینه‌کردن مجموع امتیاز معنایی. قیدها: هر سفارش حداکثر یک پنجره؛ پنجره‌های انتخاب‌شده هم‌پوشانی زمانی ندارند؛ موضوع‌های اسلایدی انتخاب‌شده **مستقل/متمایز** هستند. جست‌وجوی عقب‌گرد کامل (backtracking) روی گزینه‌های واجد شرایط انجام می‌شود؛ تای‌بریک قطعی بر اساس امتیاز، شروع و شناسه پنجره است.
4. **سفارش بدون گزینه‌ی معتبر:** تصمیم `unavailable` با علت مشخص (`empty_brief`، `no_matching_syllabus_topic`، `no_valid_window`، `no_relevant_valid_window`، `eligible_windows_blocked_by_overlap_or_topic`، `subtitle_validation_failed`). **هیچ زمان یا فایل جایگزینی ساخته نمی‌شود** و اگر فایل `<brief_id>.srt` قدیمی وجود داشته باشد حذف می‌شود.
5. **زیرنویس:** برای هر سفارش `ready` یک فایل `<brief_id>.srt` (UTF-8) در پوشه‌ی خروجی ساخته می‌شود: زمان **محلی از صفر**، برای هر قطعه یک سطر زمان‌دار `HH:MM:SS,mmm --> HH:MM:SS,mmm` با **متن اصلی** قطعه. بعد از نوشتن، فایل دوباره خوانده و با کد بررسی می‌شود: تعداد سطرها = تعداد قطعات، شروع از صفر، پایان = طول پنجره، عدم هم‌پوشانی، پیوستگی زمان بین سطرها (پایان هر سطر = شروع سطر بعد)، جمع طول‌ها = طول پنجره، انطباق متن با قطعه اصلی. اگر اعتبارسنجی شکست بخورد، تصمیم به `unavailable` برمی‌گردد و فایل حذف می‌شود.
6. **کپشن و رقیب:** کپشن مستند از قطعه‌ی منتخب (حداکثر ۱۴ کلمه نقل‌قول) + موضوع/عنوان سفارش ساخته می‌شود و طول آن با کد ≤ ۳۵ کلمه کنترل می‌شود. برای هر انتخاب، بهترین رقیب ردشده (پنجره‌ای با بالاترین امتیاز معنایی خام به‌جز انتخاب نهایی) با علت رد (`invalid_forbidden_or_voice_contact`، `overlaps_other_selection`، `lower_semantic_score`، ...) ثبت می‌شود.

## بخش هوش مصنوعی / معنایی

این بخش از دو مؤلفه‌ی مکمل (هر دو با Python استاندارد) به‌علاوه‌ی قواعد قطعی تشکیل شده است:

1. **بازنمایی برداری TF-IDF:** کاراکترهای ۳-گرام + کلمات + بی‌گرام‌های کلمه‌ای با نرمال‌سازی فارسی/عربی/انگلیسی و شباهت کسینوسی. برای هر سفارش، شباهت آن با موضوع اسلاید (عنوان + مسئله + راهکار + کلیدواژه‌ها) و با متن پنجره محاسبه می‌شود.
2. **طبقه‌بند Multinomial Naive Bayes (`NaiveBayesClassifier` در `semantic.py`):**
   - ویژگی‌ها: کاراکترهای ۳-گرام + کلمه/بی‌گرام؛ هموارسازی لاپلاس با `alpha=1.0`؛ احتمال‌ها در فضای لگاریتمی و با softmax.
   - **آموزش در زمان اجرا:** روی متن موضوعات اسلایدی موجود در `input.json` (برچسب = `topic_id`) آموزش می‌بیند. هیچ پیش‌بینی از پیش ذخیره‌شده یا شناسه‌ی ثابتی وجود ندارد؛ با ورودی جدید، مدل از نو آموزش می‌بیند.
   - **استفاده:** هم برای انتخاب موضوع متناسب با سفارش (`NB-confidence(topic | brief)`) و هم برای سنجش انطباق پنجره با موضوع (`NB-confidence(topic | window)`).
   - **اطمینان:** `posterior_confidence = max(0, (posterior - 1/K) / (1 - 1/K))` برای `K>1`؛ posterior خام نیز در `output.json` ثبت می‌شود.
3. **قواعد قطعی و کنترل‌ها:** طول پنجره ۲۰–۳۰ ثانیه، مرزهای قطعات، بازه‌های نیم‌باز، برخورد با بازه‌های ممنوع/صدای هنرجو، عدم هم‌پوشانی انتخاب‌ها، استقلال موضوع (هر موضوع حداکثر برای یک سفارش)، سقف ۳۵ کلمه‌ی کپشن و اعتبارسنجی SRT همگی با کد کنترل می‌شوند و قابل مذاکره با مدل نیستند.
4. **مدیریت خروجی ناقص/نامعتبر مدل:** اگر هیچ موضوعی از آستانه‌های شباهت و اطمینان عبور نکند (`no_matching_syllabus_topic`)، یا پنجره‌ی معتبری وجود نداشته باشد (`no_valid_window`)، یا هیچ پنجره‌ای از نظر معنایی/قواعد واجد شرایط نباشد، سفارش `unavailable` می‌شود؛ دلیل در `reasons`/`reason_fa` ثبت می‌شود و هیچ زمان یا فایل SRT جایگزینی ساخته نمی‌شود.
5. **ارزیابی (۸ نمونه: ۴ پایه، ۲ بازنویسی تازه، ۲ دشوار):**

| روش | درست از ۸ | دقت | خطاها |
|---|---:|---:|---|
| TF-IDF خام | ۷ | ۰٫۸۷۵ | E6 |
| Naive Bayes (توافق موضوع) | **۸** | **۱٫۰۰۰** | — |
| **hybrid (روش تولید)** | **۸** | **۱٫۰۰۰** | — |
| baseline کلیدواژه‌ای (Jaccard) | ۶ | ۰٫۷۵۰ | E6، E8 |

جزئیات عددی و تحلیل E6/E7/E8 و ضعف‌ها در `REPORT.md` و `semantic_eval_results.json` آمده است.

## تست‌های خودکار (۵ تست)

`python -m unittest discover -s tests -v` → هر ۵ تست پاس می‌شوند:

1. `test_1_normal_path_public_sample_cli_and_checker` — مسیر عادی: اجرای CLI مستند، تطابق ۲/۲ با `public.json`، اجرای `check.py`، وجود `B1.srt`/`B2.srt`، پنجره‌ی مرزی B2 (`[75,95)` دقیقاً ۲۰ ثانیه و تماس با صدای هنرجو N2 در ۹۵)، بررسی رقیب ردشده و کپشن ≤۳۵ کلمه.
2. `test_2_boundary_touching_intervals_exact_20_and_exact_30` — مورد مرزی: پنجره‌ی دقیقاً ۲۰ ثانیه‌ای که پایانش برابر شروع بازه‌ی ممنوع و صدای هنرجو است معتبر است؛ پنجره‌ی ۳۰ ثانیه‌ای دقیق معتبر است؛ پنجره‌ی ۳۰٫۵ ثانیه‌ای ساخته نمی‌شود و پنجره‌ی ۲۵ ثانیه‌ایِ دارای هم‌پوشانی نامعتبر است.
3. `test_3_fresh_input_new_ids_english_content` — ورودی تازه با شناسه‌های جدید (`EDIT-7`, `Q01..`, `TOP-DB`) و محتوای انگلیسی؛ آماده‌سازی و زیرنویس مستقل از شناسه‌های نمونه.
4. `test_4_semantic_failure_unavailable_and_no_substitute` — شکست معنایی: سفارش بی‌ربط (`no_matching_syllabus_topic`) و سفارش دارای موضوع ولی بدون پنجره معتبر (`no_valid_window`) هر دو `unavailable`؛ فایل‌های زیرنویس stale قبلی حذف می‌شوند و هیچ فایل جایگزینی ساخته نمی‌شود.
5. `test_5_important_rule_distinct_topics_and_no_overlap` — قاعده مهم: دو سفارش با یک موضوع اسلایدی، به دلیل قید استقلال موضوع، حداکثر یکی قابل تأمین است؛ سرویس‌دهی/هم‌پوشانی/موضوع متمایز در گزارش رعایت می‌شود و فقط برای سفارش `ready` زیرنویس ساخته می‌شود.

## ابزار هوش مصنوعی و زمان صرف‌شده

- **ابزار:** OpenCode (دستیار کدنویسی) با مدل DeepSeek V4.1 Flash. این ابزار برای طراحی داده‌ی ساختگی، نوشتن کد Python، پیاده‌سازی TF-IDF و Multinomial Naive Bayes، ساخت تست‌ها/checker، تحلیل ارزیابی و مستندسازی استفاده شد.
- **نقش ابزار در زمان اجرا:** `solution.py` هیچ اتصال شبکه‌ای، API یا کلید خارجی ندارد؛ مدل‌ها فقط با کد محلی و کتابخانه‌ی استاندارد Python در زمان اجرا آموزش می‌بینند. هیچ کلید API یا اطلاعات محرمانه‌ای ارسال یا ذخیره نشده است.
- **زمان تقریبی:** حدود ۹۰ دقیقه برای این پروژه (طراحی داده و قواعد ~۱۵ دقیقه، پیاده‌سازی پنجره‌سازی/بهینه‌سازی/SRT ~۳۰ دقیقه، تست/checker و رفع اشکال ~۲۰ دقیقه، ارزیابی، مستندسازی و بسته‌بندی ~۲۵ دقیقه). این عدد تخمینی و شامل زمان گفت‌وگو/بازبینی ابزار است.
- **اقدام بیرونی:** انجام نشده؛ همه‌چیز محلی است و داده‌ها ساختگی هستند.

## محدودیت‌ها

- داده‌ی نمونه ساختگی است؛ با داده‌ی واقعی شرکت، آستانه‌های معنایی (`0.10`، `0.20`، `0.08`، `0.28`) ممکن است نیاز به کالیبراسیون روی چند نمونه‌ی برچسب‌خورده داشته باشند.
- مدل‌های bag-of-features برای بازنویسی‌های با واژگان کاملاً متفاوت ممکن است زیر آستانه بیفتند (نمونه‌ی E6 برای TF-IDF خام) که نتیجه‌اش محافظه‌کارانه `unavailable` است، نه انتخاب اشتباه.
- Naive Bayes با فقط ۵ سند آموزشی می‌تواند posterior را بیش از حد بالا ببرد (اطمینان کاذب)؛ به همین دلیل شرط شباهت کسینوسی و قواعد قطعی نیز اعمال می‌شوند و خروجی NB به‌تنهایی تصمیم نهایی نیست. ارزیابی ۸/۸ روی ۸ نمونه‌ی ساختگی تضمینی برای داده‌ی واقعی نیست.
- قید «موضوع مستقل» به‌صورت «موضوع اسلایدی متمایز برای هر سفارش» پیاده شده است؛ اگر دو سفارش عمداً یک موضوع را بخواهند، فقط یکی قابل تأمین است.
- ساخت ویدئو انجام نمی‌شود (طبق برگه لازم نیست)؛ فقط برش زمانی + زیرنویس SRT تولید و اعتبارسنجی می‌شود.
