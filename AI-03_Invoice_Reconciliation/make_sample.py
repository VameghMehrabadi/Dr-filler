#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the synthetic public sample (input.json + public.json + sample_output).

The real exercise package was not provided; this file documents exactly how the
synthetic data was constructed so it can be replaced with real data later.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ORDERS = [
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
                "sku": "PT-101",
            },
            {
                "item_id": "P2",
                "description": "پیچ خودکار ۴×۴۰",
                "aliases": ["پیچ خودکار سایز ۴ در ۴۰", "Self-tapping screw 4x40"],
                "quantity": 100,
                "unit_price": 12000,
                "sku": "PT-102",
            },
            {
                "item_id": "P3",
                "description": "چکش ۵۰۰ گرمی",
                "aliases": ["چکش ۵۰۰ گرم", "مطرقة ۵۰۰ غرام", "Hammer 500 g"],
                "quantity": 6,
                "unit_price": 850000,
                "sku": "PT-103",
            },
            {
                "item_id": "P4",
                "description": "دستکش ایمنی",
                "aliases": ["دستکش ایمنی کار", "قفازات واقية", "Safety gloves"],
                "quantity": 12,
                "unit_price": 95000,
                "sku": "PT-104",
            },
        ],
    },
    {
        "order_id": "ORD-2002",
        "vendor": "Al-Noor Stationery",
        "vendor_aliases": ["Al-Noor Stationery", "مؤسسة النور للقرطاسیة", "موسسه النور للقرطاسیه"],
        "currency": "USD",
        "items": [
            {
                "item_id": "S1",
                "description": "دفتر یادداشت A5",
                "aliases": ["دفتر ملاحظات A5", "A5 notebook"],
                "quantity": 40,
                "unit_price": 3.5,
                "sku": "AN-201",
            },
            {
                "item_id": "S2",
                "description": "خودکار آبی",
                "aliases": ["قلم حبر أزرق", "Blue pen"],
                "quantity": 60,
                "unit_price": 1.2,
                "sku": "AN-202",
            },
            {
                "item_id": "S3",
                "description": "پوشه مقوایی",
                "aliases": ["پوشه مقوایی A4", "ملف مقوى", "Cardboard folder"],
                "quantity": 25,
                "unit_price": 2.0,
                "sku": "AN-203",
            },
            {
                "item_id": "S4",
                "description": "منگنه رومیزی",
                "aliases": ["منگنه رومیزی فلزی", "دباسة مكتبية", "Desk stapler"],
                "quantity": 10,
                "unit_price": 6.75,
                "sku": "AN-204",
            },
        ],
    },
]

INVOICES = [
    {
        "file_id": "F1",
        "text": """فاکتور فروش
فروشنده: شرکت ابزار پارس
شماره فاکتور: INV-1001
شماره سفارش: ORD-1001
ارز: تومان
اقلام:
- مته الماسه سایز ۶ میلی‌متر | تعداد: ۵ | قیمت واحد: ۴۵۰٬۰۰۰
- پیچ خودکار ۴ در ۴۰ | تعداد: ۳۰ | قیمت واحد: ۱۲٬۰۰۰
جمع جزء: ۲٬۶۱۰٬۰۰۰
تخفیف: ۱۵۰٬۰۰۰
مالیات: ۰
جمع کل: ۲٬۴۶۰٬۰۰۰""",
    },
    {
        "file_id": "F2",
        "text": """فاتورة مبيعات
البائع: شركة أدوات پارس
رقم الفاتورة: INV-1002
رقم الطلب: ORD-1001
العملة: تومان
البنود:
- مطرقة ۵۰۰ غرام | الكمية: ٢ | سعر الوحدة: ٨٥٠٬٠٠٠
- قفازات واقية | الكمية: ٤ | سعر الوحدة: ٩٥٬٠٠٠
الخصم: ٠
الضريبة: ٢٠٨٬٠٠٠
الإجمالي: ٢٬٢٨٨٬٠٠٠""",
    },
    {
        "file_id": "F3",
        "text": """Invoice
Vendor: Pars Tools Co.
Invoice No: INV-1001
Order No: ORD-1001
Currency: IRT
Items:
- Diamond drill bit 6 mm | Qty: 7 | Unit Price: 460,000
- Self-tapping screw 4x40 | Qty: 30 | Unit Price: 12,000
Discount: 0
Tax: 0
Total: 3,580,000""",
    },
    {
        "file_id": "F4",
        "text": """فاکتور فروش
فروشنده: شرکت ابزار پارس
شماره فاکتور: INV-1003
شماره سفارش: ORD-1001
ارز: تومان
اقلام:
- مته الماسه ۶ میلی‌متری | تعداد: ۴ | قیمت واحد: ۴۵۰٬۰۰۰
- پیچ خودکار سایز ۴×۴۰ | تعداد: ۲۰ | قیمت واحد: ۱۲٬۰۰۰
تخفیف: ۰
مالیات: ۰
جمع کل: ۲٬۱۴۰٬۰۰۰""",
    },
    {
        "file_id": "F5",
        "text": """Invoice
Vendor: Pars Tools Co.
Invoice No: INV-1004
Order No: ORD-1001
Currency: IRT
Items:
- Hammer 500 g | Qty: 2 | Unit Price: 900,000
- Safety gloves | Qty: 2 | Unit Price: 95,000
Discount: 0
Tax: 0
Total: 1,990,000""",
    },
    {
        "file_id": "F6",
        "text": """فاکتور فروش
فروشنده: شرکت ابزار پارس
شماره فاکتور: INV-1005
شماره سفارش: ORD-1001
ارز: تومان
اقلام:
- چکش ۵۰۰ گرمی | تعداد: ۵ | قیمت واحد: ۸۵۰٬۰۰۰
تخفیف: ۰
مالیات: ۰
جمع کل: ۴٬۲۵۰٬۰۰۰""",
    },
    {
        "file_id": "F7",
        "text": """فاتورة مبيعات
البائع: شركة أدوات پارس
رقم الفاتورة: INV-1006
رقم الطلب: ORD-1001
العملة: تومان
البنود:
- مطرقة ۵۰۰ غرام | الكمية: ٤ | سعر الوحدة: ٨٥٠٬٠٠٠
- قفازات واقية | الكمية: ٨ | سعر الوحدة: ٩٥٬٠٠٠
الخصم: ١٦٠٬٠٠٠
الضريبة: ٠
الإجمالي: ٤٬٠٠٠٬٠٠٠""",
    },
    {
        "file_id": "F8",
        "text": """Invoice
Vendor: Al-Noor Stationery
Invoice No: AN-001
Order No: ORD-2002
Currency: USD
Items:
- A5 notebook | Qty: 15 | Unit Price: 3.50
- Blue pen | Qty: 20 | Unit Price: 1.20
- Cardboard folder | Qty: 5 | Unit Price: 2.00
- Desk stapler | Qty: 2 | Unit Price: 6.75
Discount: 0
Tax: 1.50
Total: 101.50""",
    },
    {
        "file_id": "F9",
        "text": """فاتورة مبيعات
البائع: مؤسسة النور للقرطاسیة
رقم الفاتورة: AN-002
رقم الطلب: ORD-2002
العملة: دولار
البنود:
- دفتر ملاحظات A5 | الكمية: ١٠ | سعر الوحدة: ٣٫٥
- قلم حبر أزرق | الكمية: ١٥ | سعر الوحدة: ١٫٢
الخصم: ٣
الضريبة: ٠
الإجمالي: ٥٠""",
    },
    {
        "file_id": "F10",
        "text": """فاکتور فروش
فروشنده: Al-Noor Stationery
شماره فاکتور: AN-003
شماره سفارش: ORD-2002
ارز: دلار
اقلام:
- پوشه مقوایی A4 | تعداد: ۴ | قیمت واحد: نامشخص
- منگنه رومیزی فلزی | تعداد: ۱ | قیمت واحد: ۶٫۷۵
تخفیف: ۰
مالیات: ۰
جمع کل: ۱۴٫۷۵""",
    },
    {
        "file_id": "F11",
        "text": """Invoice
Vendor: Al-Noor Stationery
Invoice No: AN-004
Order No: ORD-2002
Currency: EUR
Items:
- A5 notebook | Qty: 5 | Unit Price: 3.50
- Blue pen | Qty: 5 | Unit Price: 1.20
Discount: 0
Tax: 0
Total: 23.50""",
    },
    {
        "file_id": "F12",
        "text": """فاکتور فروش
فروشنده: Al-Noor Stationery
شماره فاکتور: ناخوانا
شماره سفارش: ORD-2002
ارز: دلار
اقلام:
- منگنه رومیزی فلزی | تعداد: ۲ | قیمت واحد: ۶٫۷۵
تخفیف: ۰
مالیات: ۰
جمع کل: ۱۳٫۵۰""",
    },
]

PUBLIC_DECISIONS = {
    "F1": "clean",
    "F2": "clean",
    "F3": "duplicate",
    "F4": "review",
    "F5": "review",
    "F6": "review",
    "F7": "clean",
    "F8": "clean",
    "F9": "clean",
    "F10": "review",
    "F11": "review",
    "F12": "review",
}


def main() -> None:
    data = {"orders": ORDERS, "invoices": INVOICES}
    with (ROOT / "input.json").open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with (ROOT / "public.json").open("w", encoding="utf-8") as f:
        json.dump({"decisions": PUBLIC_DECISIONS}, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote input.json and public.json")


if __name__ == "__main__":
    main()
