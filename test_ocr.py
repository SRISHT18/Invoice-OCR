"""
test_ocr.py — offline unit test (no server required)
Generates a synthetic invoice image, runs the full pipeline, prints results.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io

# ── Generate a synthetic invoice image ────────────────────────────────────────
def make_fake_invoice() -> np.ndarray:
    img = Image.new("RGB", (800, 1000), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    try:
        font_big  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_med  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        font_small= ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except Exception:
        font_big = font_med = font_small = ImageFont.load_default()

    lines = [
        ("ACME Corp Ltd.",                    50,  50,  font_big,  (30, 30, 30)),
        ("123 Business Ave, New York 10001",  50,  90,  font_small,(80, 80, 80)),
        ("INVOICE",                           50, 150,  font_big,  (0, 80, 180)),
        ("Invoice No:  INV-2024-00842",       50, 200,  font_med,  (30, 30, 30)),
        ("Invoice Date: 15/06/2024",          50, 235,  font_med,  (30, 30, 30)),
        ("Due Date:     30/06/2024",          50, 270,  font_med,  (30, 30, 30)),
        ("Bill To:",                          50, 320,  font_med,  (100,100,100)),
        ("Wayne Enterprises",                 50, 350,  font_med,  (30, 30, 30)),
        ("456 Gotham St, Gotham 20002",       50, 380,  font_small,(80, 80, 80)),
        ("Description          Qty  Unit $  Total $", 50, 440, font_small,(50,50,50)),
        ("-" * 65,                            50, 465,  font_small,(180,180,180)),
        ("Widget Pro             10   99.99   999.90",  50, 490, font_small,(30,30,30)),
        ("Service Plan            1  250.00   250.00",  50, 515, font_small,(30,30,30)),
        ("Support Hours           5   75.00   375.00",  50, 540, font_small,(30,30,30)),
        ("-" * 65,                            50, 570,  font_small,(180,180,180)),
        ("Subtotal:  $1,624.90",              50, 600,  font_med,  (30, 30, 30)),
        ("Tax (8%):  $129.99",               50, 635,  font_med,  (30, 30, 30)),
        ("Total Amount Due:  $1,754.89",      50, 680,  font_big,  (0, 120, 60)),
    ]

    for text, x, y, font, color in lines:
        draw.text((x, y), text, fill=color, font=font)

    draw.rectangle([40, 140, 760, 145], fill=(0, 80, 180))

    arr = np.array(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


# ── Run the pipeline ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from main import preprocess_image, ocr_with_tesseract, ocr_with_easyocr
    from main import clean_text, parse_invoice_fields

    print("=" * 60)
    print("  Invoice OCR — Local Test")
    print("=" * 60)

    img = make_fake_invoice()
    print("[1] Synthetic invoice image created.")

    preprocessed = preprocess_image(img)
    print("[2] Image preprocessed (OpenCV).")

    tess_text, tess_conf = ocr_with_tesseract(preprocessed)
    print(f"[3] Tesseract OCR done (confidence: {tess_conf:.1f}%)")

    easy_text, easy_conf = ocr_with_easyocr(img)
    print(f"[4] EasyOCR done      (confidence: {easy_conf:.1f}%)")

    # Pick best
    if easy_conf >= tess_conf:
        raw = easy_text
        engine = "EasyOCR"
    else:
        raw = tess_text
        engine = "Tesseract"

    print(f"[5] Selected engine: {engine}")

    clean = clean_text(raw)
    print("[6] Text cleaned.")

    fields = parse_invoice_fields(clean)
    print("[7] Fields extracted.\n")

    print("-" * 60)
    print("EXTRACTED INVOICE FIELDS:")
    print("-" * 60)
    for k, v in fields.items():
        if k == "line_items":
            print(f"  line_items ({len(v)} items):")
            for item in v:
                print(f"    {item}")
        else:
            print(f"  {k:<20}: {v}")

    print("\nRAW OCR TEXT (first 400 chars):")
    print(clean[:400])
    print("=" * 60)
