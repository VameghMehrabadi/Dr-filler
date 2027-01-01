# AI-03 — تطبیق فاکتورهای چندقلمی و خرید مرحله‌ای

پیاده‌سازی کامل تمرین `AI-03 / AL ROWADS` با **Python 3 و فقط کتابخانه‌ی استاندارد** (بدون وابستگی خارجی، بدون کلید API و بدون سرویس بیرونی).

> **نکته‌ی مهم درباره‌ی داده:** بسته‌ی اصلی تمرین (شامل `input.json`، `public.json` و `check.py` شرکت) در دسترس نبود؛ بنابراین یک نمونه‌ی ساختگی واقع‌گرایانه با ۱۲ فاکتور فارسی/عربی/انگلیسی و ۲ سفارش ساخته شد (`make_sample.py`). ساختار ورودی/خروجی و کد به‌گونه‌ای نوشته شده که با جایگزینی `input.json` واقعی (با همین ساختار) بدون تغییر کد اجرا شود. تصمیم‌های گزارش‌شده فقط روی داده‌ی ساختگی و `public.json` محلی اعتبارسنجی شده‌اند.

## ساختار پوشه

```
AI-03_Invoice_Reconciliation/
├── solution.py                 # برنامه اصلی (CLI + استخراج + قواعد قطعی + تطبیق هیبریدی)
├── semantic.py                 # TF-IDF + طبقه‌بند Multinomial Naive Bayes + محافظ تضاد ویژگی
├── semantic_eval.py            # ارزیابی ۸ نمونه‌ی برچسب‌خورده در برابر baseline کلیدواژه‌ای
├── semantic_eval_results.json  # خروجی عددی ارزیابی
├── make_sample.py              # سازنده داده ساختگی (input.json و public.json)
├── input.json                  # ورودی نمونه: ۲ سفارش، ۱۲ فاکتور
├── public.json                 # برچسب‌های عمومی تصمیم‌ها
├── output.json                 # خروجی نمونه تولیدشده
├── check.py                    # بررسی محلی: python check.py output.json public.json
├── tests/test_solution.py      # ۶ تست خودکار (unittest)
├── requirements.txt            # خالی (بدون وابستگی)
├── README.md
└── REPORT.md                   # گزارش مقایسه‌ی روش معنایی، دقت و تحلیل خطا
```

## نصب و اجرا

نیازمندی: Python 3.10 یا بالاتر. هیچ کتابخانه‌ای لازم نیست (`requirements.txt` خالی است).

```bash
# 1) اجرای برنامه با مسیر ورودی و خروجی
python solution.py --input input.json --output output.json

# 2) بررسی خروجی نمونه در برابر برچسب‌های عمومی (بدون نصب کتابخانه)
python check.py output.json public.json

# 3) اجرای تست‌های خودکار
python -m unittest discover -s tests -v

# 4) بازتولید داده‌ی نمونه و ارزیابی معنایی (اختیاری)
python make_sample.py
python semantic_eval.py
```

خروجی مورد انتظار در نمونه:

- `solution.py`: `Wrote output.json (12 invoices: {'clean': 5, 'duplicate': 1, 'review': 6})`
- `check.py`: `public decisions: 12/12 matched` و `RESULT: PASS (12 decisions verified)`
- تست‌ها: `Ran 6 tests ... OK`
- ارزیابی معنایی: مدل نهایی (hybrid + محافظ) `8/8`؛ baseline کلیدواژه‌ای `5/8` (جزئیات در `REPORT.md`).

## ورودی (input.json)

```json
{
  "orders": [
    {
      "order_id": "ORD-1001",
      "vendor": "Pars Tools Co.",
      "vendor_aliases": ["شرکت ابزار پارس", "شركة أدوات پارس", "Pars Tools Co."],
      "currency": "IRT",
      "items": [
        {
          "item_id": "P1",
          "description": "مته الماسه ۶ میلی‌متر",
          "aliases": ["متهٔ الماسی ۶ میلی‌متر", "Diamond drill bit 6 mm"],
          "quantity": 20,
          "unit_price": 450000,
          "sku": "PT-101"
        }
      ]
    }
  ],
  "invoices": [
    { "file_id": "F1", "text": "متن فاکتور فارسی/عربی/انگلیسی ..." }
  ]
}
```

واحدها:
- `quantity`: تعداد قلم (عدد بدون واحد).
- `unit_price` اقلام و مبالغ `discount`، `tax`، `total`: **مبلغ مطلق در واحد ارز همان سفارش** (تخفیف و مالیات «مبلغ» هستند نه درصد).
- ارزها به کد یکسان نگاشت می‌شوند: `تومان/IRT → IRT`، `ریال/IRR → IRR`، `دلار/USD/$ → USD`، `یورو/EUR/€ → EUR`.
- تاریخ/زمان در این تمرین وجود ندارد.

قالب متن فاکتور: خطوط `برچسب: مقدار` با برچسب‌های فارسی/عربی/انگلیسی و خطوط اقلام به شکل
`- شرح کالا | تعداد: ... | قیمت واحد: ...` (اختیاری: `کد کالا: ...`).

## خروجی (output.json)

دو بخش اصلی طبق راهنمای مشترک: `decisions` (نگاشت شناسه‌ی سند به تصمیم) و `details` غیرخالی. نمونه‌ی خلاصه‌شده:

```json
{
  "decisions": { "F1": "clean", "F3": "duplicate", "F5": "review" },
  "details": {
    "schema_version": "ai03-output-v1",
    "units": { "amounts": "...", "quantities": "...", "total_difference": "..." },
    "semantic_matcher": {
      "method": "hybrid semantic matcher: TF-IDF ... + Multinomial Naive Bayes item classifier; deterministic ... conflict guard",
      "ml_classifier": {
        "type": "MultinomialNaiveBayes",
        "alpha": 1.0,
        "features": "char 3-grams + word unigrams/bigrams",
        "trained_on": "per-order item descriptions and aliases (labels = item_id)",
        "training_mode": "fit at runtime on the input catalog; no fixed/precomputed predictions"
      },
      "embedding_weight": 0.6,
      "naive_bayes_weight": 0.4,
      "match_threshold": 0.5,
      "ambiguity_margin": 0.02
    },
    "summary": {
      "decision_counts": { "clean": 5, "review": 6, "duplicate": 1 },
      "orders_final_balances": { "ORD-1001": { "P1": 15, "P2": 70, "P3": 0, "P4": 0 } },
      "reconstructable_from_clean_items": { "ORD-1001": { "ok": true, "items": [ "..."] } }
    },
    "invoices": {
      "F1": {
        "decision": "clean",
        "reasons": [],
        "errors": [],
        "duplicate_of": null,
        "extracted": {
          "vendor": { "value": "Pars Tools Co.", "evidence": "..." },
          "invoice_no": { "value": "INV-1001", "evidence": "..." },
          "order_no": { "value": "ORD-1001", "evidence": "..." },
          "currency": { "value": "IRT", "evidence": "..." },
          "items": [
            {
              "line_no": 1,
              "description": "مته الماسه سایز 6 میلیمتر",
              "description_raw": "مته الماسه سایز 6 میلیمتر",
              "qty": 5,
              "unit_price": 450000,
              "evidence": "- مته الماسه سایز ۶ میلی‌متر | تعداد: ۵ | قیمت واحد: ۴۵۰٬۰۰۰",
              "matched_item_id": "P1",
              "match": {
                "method": "hybrid_embedding_naive_bayes",
                "score": 0.8882,
                "margin": 0.8882,
                "ambiguous": false,
                "embedding_score": 0.8136,
                "naive_bayes_posterior": 1.0,
                "classifier_top": "P1",
                "conflict": null,
                "top_candidates": [
                  { "item_id": "P1", "score": 0.8882, "embedding_score": 0.8136, "naive_bayes_posterior": 1.0 }
                ]
              }
            }
          ],
          "discount": { "value": 150000, "present": true, "evidence": "..." },
          "tax": { "value": 0, "present": true, "evidence": "..." },
          "stated_total": { "value": 2460000, "evidence": "..." }
        },
        "line_checks": [
          { "line_no": 1, "matched_item_id": "P1", "qty": 5, "unit_price": 450000,
            "order_unit_price": 450000, "price_match": true,
            "remaining_before": 20, "qty_within_remaining": true }
        ],
        "aggregate_checks": [],
        "computed_total": 2460000, "stated_total": 2460000,
        "total_difference_definition": "stated_total - computed_total",
        "total_difference": 0,
        "balance_before": { "P1": 20, "P2": 100, "P3": 6, "P4": 12 },
        "balance_after": { "P1": 15, "P2": 70, "P3": 6, "P4": 12 },
        "balance_effect": [ { "item_id": "P1", "qty_consumed": 5, "remaining_before": 20, "remaining_after": 15 } ]
      }
    }
  }
}
```

هر تصمیم از طریق `details.invoices[file_id]` به داده، شاهد متنی (`evidence`)، خطاها (`errors[].code/field/message_fa/evidence`)، خروجی مدل معنایی (`embedding_score`، `naive_bayes_posterior`، `conflict`)، اختلاف جمع و مانده‌ی قبل/بعد وصل است. **همه‌ی اعداد در JSON به صورت نوع عددی نوشته می‌شوند (نه رشته)**؛ برای مقدار ناخوانا `null` و علت آن ثبت می‌شود.

### تعریف `total_difference`
`total_difference = stated_total - computed_total`، که در آن:
`computed_total = Σ(qty × unit_price) − discount + tax` (تخفیف/مالیاتِ ذکرنشده = ۰؛ مقدار ناخوانا = نامعلوم و باعث `review` می‌شود).

## قواعد تصمیم (کنترل قطعی با کد)

1. **استخراج با شاهد:** از هر متن، فروشنده، شماره فاکتور، شماره سفارش، ارز، اقلام (شرح، تعداد، قیمت واحد)، تخفیف، مالیات و جمع کل به همراه خط شاهد استخراج می‌شود. ارقام فارسی/عربی به ASCII تبدیل و جداکننده‌های هزار/اعشار یکسان‌سازی می‌شوند. مقدار ناخوانا (`نامشخص`، `ناخوانا`، `???`، `illegible`، `unknown`، ...) هرگز با مقدار سفارش پر نمی‌شود.
2. **تکرار در ترتیب ورودی:** اگر ترکیب `(فروشنده، شماره فاکتور)` قبلاً دیده شده باشد، سند دوم `duplicate` است (`duplicate_of` = شناسه سند اول). فروشنده با aliasهای سفارش به نام کانونیک همان فروشنده نگاشت می‌شود تا تکرار بین زبان‌های مختلف هم تشخیص داده شود. شماره‌ی ناخوانا وارد کلید تکرار نمی‌شود.
3. **اعتبارسنجی سند:** سفارش باید وجود داشته باشد؛ فروشنده و ارز باید با سفارش بخوانند؛ هر قلم باید با مدل معنایی (یا SKU) به قلم سفارش نگاشت شود؛ قیمت واحد باید دقیقاً با قیمت سفارش برابر باشد؛ تعداد هر قلم (و مجموع چند سطر از یک قلم) نباید از مانده‌ی پیش از فاکتور بیشتر باشد؛ جمع کل باید با محاسبه برابر باشد (تلورانس ۰٫۰۰۵).
4. **اولویت تصمیم:** `duplicate` > `review` (هر نقص/مغایرت/ناخوانا/ابهام معنایی) > `clean`. «سالم صرفاً برای شبیه‌سازی مانده است».
5. **مانده‌ها:** فقط سند `clean` مانده‌ها را کم می‌کند؛ سند `review` یا `duplicate` هیچ اثری روی مانده ندارد (حتی سطرهای سالم یک سند مشکوک). مانده‌ی منفی ممکن نیست.
6. **بازسازی‌پذیری:** `summary.reconstructable_from_clean_items` بررسی می‌کند `مقدار سفارش − مقدار فاکتورشده در اسناد clean = مانده نهایی` برای همه اقلام.

## بخش هوش مصنوعی / معنایی

این بخش دو مؤلفه‌ی مکمل دارد: یک **بازنمایی برداری** و یک **طبقه‌بند یادگیری ماشین** (هر دو با Python استاندارد)، به‌علاوه‌ی محافظ قطعی:

1. **بازنمایی برداری TF-IDF:** کاراکترهای ۳-گرام + کلمه + بی‌گرام کلمه‌ای، با نرمال‌سازی فارسی/عربی/انگلیسی و شباهت کسینوسی. برای هر قلم سفارش، بیشترین شباهت بین شرح فاکتور و شرح/aliasهای آن قلم محاسبه می‌شود.
2. **طبقه‌بند Multinomial Naive Bayes (`NaiveBayesClassifier` در `semantic.py`):**
   - ویژگی‌ها: همان کاراکترهای ۳-گرام + کلمه/بی‌گرام؛ هموارسازی لاپلاس با `alpha=1.0`؛ احتمال‌ها در فضای لگاریتمی و با softmax محاسبه می‌شوند.
   - **آموزش در زمان اجرا:** برای هر سفارش یک طبقه‌بند جداگانه روی شرح و aliasهای اقلام همان سفارش با برچسب `item_id` ساخته می‌شود (`ItemMatcher.__init__`). هیچ پیش‌بینی از پیش ذخیره‌شده یا شناسه‌ی ثابتی وجود ندارد؛ با `input.json` جدید، مدل از نو آموزش می‌بیند.
   - امتیاز نهایی هر قلم: `0.60 × TF-IDF cosine + 0.40 × NB posterior`، با شرط `score >= 0.50` و حاشیه‌ی ابهام `>= 0.02`.
3. **محافظ قطعی تضاد ویژگی (`attribute_conflict`):** رنگ/جنس/عدد متضاد (مثل «آهنی» در برابر «الماسه» یا «قرمز» در برابر «آبی») تطبیق را قطعاً رد می‌کند، حتی اگر مدل احتمال بالا بدهد. تطبیق دقیق SKU نیز در صورت وجود SKU معتبر انجام می‌شود.
4. **خروجی قابل‌بازرسی:** برای هر قلم، `embedding_score`، `naive_bayes_posterior`، `classifier_top`، `top_candidates` و در صورت رد، `conflict` با ویژگی‌های متضاد در `output.json` ثبت می‌شود.
5. **مدیریت خروجی ناقص/نامعتبر مدل:** اگر امتیاز زیر آستانه باشد (`item_not_found`)، یا مدل/بازنمایی دو قلم نزدیک ببیند (`ambiguous_item_match`)، یا تضاد ویژگی باشد (`attribute_conflict`)، یا شرح/قیمت/تعداد ناخوانا باشد، سند `review` می‌شود و هیچ قیمت یا تعدادی از سفارش حدس زده نمی‌شود.
6. **ارزیابی (۸ نمونه: ۴ پایه، ۲ بازنویسی تازه، ۲ دشوار):**

| روش | درست از ۸ | دقت | خطاها |
|---|---:|---:|---|
| TF-IDF خام | ۶ | ۰٫۷۵۰ | E6، E7 |
| TF-IDF + محافظ تضاد | ۷ | ۰٫۸۷۵ | E6 |
| Naive Bayes به‌تنهایی | ۶ | ۰٫۷۵۰ | E7، E8 |
| hybrid خام (TF-IDF + NB) | ۶ | ۰٫۷۵۰ | E7، E8 |
| **hybrid + محافظ تضاد (روش نهایی)** | **۸** | **۱٫۰۰۰** | — |
| baseline کلیدواژه‌ای (Jaccard) | ۵ | ۰٫۶۲۵ | E5، E6، E7 |

جزئیات عددی هر نمونه، تحلیل E6/E7/E8 و ضعف‌ها در `REPORT.md` و `semantic_eval_results.json` آمده است.

## تست‌های خودکار (۶ تست)

`python -m unittest discover -s tests -v` → هر ۶ تست پاس می‌شوند:

1. `test_1_normal_path_public_sample_and_cli` — مسیر عادی: اجرای CLI با دستور مستند، تطابق ۱۲/۱۲ با `public.json`، اجرای `check.py`، بررسی مانده‌ی F1/F7 و ناخوانا بودن قیمت F10.
2. `test_2_boundary_exact_remaining_then_zero` — مورد مرزی: فاکتور با تعداد دقیقاً برابر مانده `clean` است و مانده را صفر می‌کند؛ فاکتور بعدی با ۱ عدد اضافه `review` می‌شود.
3. `test_3_fresh_input_new_ids_vendors_and_languages` — ورودی تازه با شناسه‌ها/فروشنده‌های جدید و متن انگلیسی/فارسی؛ بدون وابستگی به شناسه‌های نمونه.
4. `test_4_semantic_failure_attribute_conflict_and_unreadable_price` — شکست معنایی: تضاد ویژگی «مته آهنی» با «مته الماسه» و قیمت ناخوانا؛ تصمیم `review`، عدم حدس از سفارش، عدم تغییر مانده.
5. `test_5_duplicate_priority_over_discrepancies_and_no_balance_effect` — قاعده‌ی مهم: تکرار بر مغایرت‌ها اولویت دارد (با وجود `total_mismatch` و `unit_price_mismatch`، تصمیم `duplicate` است) و مانده تغییر نمی‌کند.
6. `test_6_suspect_invoice_does_not_partially_reduce_balance` — سند مشکوک هیچ‌کدام از سطرهایش (حتی سطر سالم) مانده را کم نمی‌کند.

## ابزار هوش مصنوعی و زمان صرف‌شده

- **ابزار:** OpenCode (دستیار کدنویسی) با مدل DeepSeek V4.1 Flash. این ابزار برای طراحی داده‌ی ساختگی، نوشتن کد Python، پیاده‌سازی TF-IDF و Multinomial Naive Bayes، ساخت تست‌ها/checker، تحلیل ارزیابی و مستندسازی استفاده شد.
- **نقش ابزار در زمان اجرا:** `solution.py` هیچ اتصال شبکه‌ای، API یا کلید خارجی ندارد؛ مدل‌ها فقط با کد محلی و کتابخانه‌ی استاندارد Python در زمان اجرا آموزش می‌بینند. هیچ کلید API یا اطلاعات محرمانه‌ای ارسال یا ذخیره نشده است.
- **زمان تقریبی:** حدود ۹۰ دقیقه برای این پروژه (طراحی داده و قواعد ~۱۵ دقیقه، پیاده‌سازی ~۳۰ دقیقه، تست/checker و رفع اشکال ~۲۰ دقیقه، ارزیابی، مستندسازی و بسته‌بندی ~۲۵ دقیقه). این عدد تخمینی و شامل زمان گفت‌وگو/بازبینی ابزار است.
- **اقدام بیرونی:** انجام نشده؛ همه‌چیز محلی است و داده‌ها ساختگی هستند.

## محدودیت‌ها

- داده‌ی نمونه ساختگی است؛ اگر داده‌ی واقعی شرکت برچسب‌ها یا ساختار کلید متفاوتی داشته باشد، ممکن است نیاز به افزودن چند الگوی برچسب/alias باشد. کد برای ورودی تازه با همان ساختار طراحی شده است.
- مدل‌های TF-IDF و Naive Bayes کیسه‌ای از ویژگی‌های متنی‌اند؛ مترادف‌های کاملاً متفاوت بدون alias، یا توصیف با واژه‌های اضافه‌ی زیاد، ممکن است امتیاز را پایین بیاورد و سیستم محافظه‌کارانه `review` بدهد. محافظ تضاد ویژگی نیز فقط گروه‌های رنگ/جنس/عدد تعریف‌شده را می‌شناسد و واژه‌نامه‌ی آن عمداً کوچک و قابل‌گسترش است.
- Naive Bayes روی چند نمونه‌ی کوتاه هر قلم آموزش می‌بیند؛ در E7/E8 دیدیم که می‌تواند به سرِ عبارت مشترک بیش‌اعتماد شود. به همین دلیل خروجی آن هرگز به‌تنهایی تصمیم نهایی نیست و محافظ قطعی و آستانه‌ها اعمال می‌شوند.
- ارزیابی روی ۸ نمونه‌ی ساختگی است و ۸/۸ نتیجه‌ی تضمینی برای داده‌ی واقعی نیست؛ برای داده‌ی واقعی کالیبراسیون آستانه توصیه می‌شود.
