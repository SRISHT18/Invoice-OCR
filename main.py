"""
Invoice OCR + Data Extraction API
Libraries: FastAPI, pytesseract, EasyOCR, OpenCV, PyMuPDF, regex, pandas
"""

import io
import re
import json
import tempfile
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import pytesseract
import easyocr
import fitz  # PyMuPDF
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Invoice OCR API",
    description="Extract invoice data using OCR (pytesseract + EasyOCR), OpenCV, and PyMuPDF",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize EasyOCR reader once at startup (English)
reader = easyocr.Reader(["en"], gpu=False)


# ── Pydantic Models ────────────────────────────────────────────────────────────
class InvoiceData(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    vendor_name: Optional[str] = None
    vendor_address: Optional[str] = None
    customer_name: Optional[str] = None
    total_amount: Optional[str] = None
    subtotal: Optional[str] = None
    tax_amount: Optional[str] = None
    currency: Optional[str] = None
    line_items: list = []
    raw_text: str = ""
    ocr_engine: str = ""
    confidence: Optional[float] = None
    pages_processed: int = 0


# ── Step 1: PDF → Image Conversion (PyMuPDF) ──────────────────────────────────
def pdf_to_images(pdf_bytes: bytes) -> list[np.ndarray]:
    """Convert each PDF page to a numpy image array using PyMuPDF (fitz)."""
    images = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        # Render at 2x DPI for better OCR accuracy
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        images.append(img)
    doc.close()
    return images


# ── Step 2: Image Preprocessing (OpenCV) ──────────────────────────────────────
def preprocess_image(img: np.ndarray) -> np.ndarray:
    """
    OpenCV pipeline:
      1. Grayscale
      2. Deskew
      3. Denoise
      4. Adaptive thresholding
      5. Morphological cleanup
    """
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Deskew using Hough line transform
    gray = deskew(gray)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive threshold (handles uneven lighting)
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Morphological opening to remove small noise blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return cleaned


def deskew(gray: np.ndarray) -> np.ndarray:
    """Correct image skew using moments."""
    try:
        coords = np.column_stack(np.where(gray < 128))
        if len(coords) == 0:
            return gray
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) > 0.5:
            (h, w) = gray.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            gray = cv2.warpAffine(
                gray, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )
    except Exception:
        pass
    return gray


# ── Step 3: OCR Text Extraction ────────────────────────────────────────────────
def ocr_with_tesseract(img: np.ndarray) -> tuple[str, float]:
    """Run pytesseract OCR and return (text, avg_confidence)."""
    # Custom config: OEM 3 (LSTM), PSM 6 (uniform block of text)
    config = "--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,/:$€£¥%#@&-_ "
    data = pytesseract.image_to_data(img, config=config, output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(img, config=config)

    # Compute average confidence (ignore -1 values)
    confs = [c for c in data["conf"] if c != -1]
    avg_conf = sum(confs) / len(confs) if confs else 0.0

    return text.strip(), round(avg_conf, 2)


def ocr_with_easyocr(img: np.ndarray) -> tuple[str, float]:
    """Run EasyOCR and return (text, avg_confidence)."""
    results = reader.readtext(img, detail=1, paragraph=False)
    lines = []
    confs = []
    for (_, text, conf) in results:
        lines.append(text)
        confs.append(conf)
    full_text = "\n".join(lines)
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    return full_text.strip(), round(avg_conf * 100, 2)


def extract_text_from_images(
    images: list[np.ndarray], engine: str = "auto"
) -> tuple[str, float, str]:
    """
    Extract text from all images, picking the best engine.
    Returns (combined_text, confidence, engine_used).
    """
    all_text_tess, all_text_easy = [], []
    conf_tess_total, conf_easy_total = 0.0, 0.0

    for img in images:
        preprocessed = preprocess_image(img)

        t_text, t_conf = ocr_with_tesseract(preprocessed)
        all_text_tess.append(t_text)
        conf_tess_total += t_conf

        e_text, e_conf = ocr_with_easyocr(img)  # EasyOCR prefers colour
        all_text_easy.append(e_text)
        conf_easy_total += e_conf

    n = len(images) or 1
    avg_tess = conf_tess_total / n
    avg_easy = conf_easy_total / n

    if engine == "tesseract":
        return "\n\n".join(all_text_tess), avg_tess, "tesseract"
    elif engine == "easyocr":
        return "\n\n".join(all_text_easy), avg_easy, "easyocr"
    else:  # auto: pick higher confidence
        if avg_easy >= avg_tess:
            return "\n\n".join(all_text_easy), avg_easy, "easyocr (auto)"
        return "\n\n".join(all_text_tess), avg_tess, "tesseract (auto)"


# ── Step 4: Clean Extracted Text ──────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Normalize whitespace and common OCR artefacts."""
    # Remove non-printable chars except newline
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing spaces per line
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


# ── Step 5: Regex Field Extraction ────────────────────────────────────────────
INVOICE_NUMBER_PATTERNS = [
    r"(?:invoice\s*(?:no|number|num|#)[:\s#]*)([\w\-/]+)",
    r"(?:inv[:\s#]*)([\w\-/]+)",
    r"(?:bill\s*(?:no|number)[:\s#]*)([\w\-/]+)",
    r"#\s*(INV[\w\-/]+)",
]

DATE_PATTERNS = [
    r"\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b",
    r"\b(\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\b",
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b",
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
]

AMOUNT_PATTERNS = [
    r"(?:total\s*(?:amount|due|payable)?[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
    r"(?:grand\s*total[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
    r"(?:amount\s*due[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
    r"(?:balance\s*due[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
    r"(?:total[:\s]+)([\$€£¥]?\s*[\d,]+\.\d{2})\b",
]

SUBTOTAL_PATTERNS = [
    r"(?:sub\s*total[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
    r"(?:subtotal[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
]

TAX_PATTERNS = [
    r"(?:tax(?:\s*\([^)]*\))?[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
    r"(?:gst|vat|hst)[:\s]*([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
    r"(?:sales\s*tax[:\s]*)([\$€£¥]?\s*[\d,]+\.?\d{0,2})",
]

VENDOR_PATTERNS = [
    r"(?:from[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:vendor[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:seller[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:billed\s*by[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:company[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
]

CUSTOMER_PATTERNS = [
    r"(?:bill\s*to[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:to[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:customer[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:client[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
    r"(?:sold\s*to[:\s]+)([A-Z][A-Za-z\s&.,'-]{2,50})",
]

LINE_ITEM_PATTERN = re.compile(
    r"^(.+?)\s{2,}(\d+)\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s*$",
    re.MULTILINE,
)


def _first_match(text: str, patterns: list[str]) -> Optional[str]:
    lower = text.lower()
    for pat in patterns:
        m = re.search(pat, lower, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None


def extract_dates(text: str) -> list[str]:
    dates = []
    for pat in DATE_PATTERNS:
        dates.extend(re.findall(pat, text, re.IGNORECASE))
    return list(dict.fromkeys(dates))  # deduplicate preserving order


def extract_currency(text: str) -> Optional[str]:
    if "$" in text:
        return "USD"
    if "€" in text:
        return "EUR"
    if "£" in text:
        return "GBP"
    if "¥" in text:
        return "JPY"
    if re.search(r"\bINR\b|\bRs\.?\b", text):
        return "INR"
    return None


def extract_line_items(text: str) -> list[dict]:
    items = []
    for m in LINE_ITEM_PATTERN.finditer(text):
        items.append(
            {
                "description": m.group(1).strip(),
                "quantity": int(m.group(2)),
                "unit_price": m.group(3),
                "total": m.group(4),
            }
        )
    return items


def extract_address(text: str) -> Optional[str]:
    """Rough heuristic: grab lines with postal/zip codes."""
    addr_pattern = re.compile(
        r"(\d+\s+[\w\s]+(?:street|st|avenue|ave|road|rd|blvd|lane|ln|drive|dr|court|ct)[.,]?\s*[\w\s]*,?\s*[\w\s]+,?\s*\d{5,6})",
        re.IGNORECASE,
    )
    m = addr_pattern.search(text)
    return m.group(1).strip() if m else None


def parse_invoice_fields(text: str) -> dict:
    """Run all regex extractors and return a structured dict."""
    inv_num = _first_match(text, INVOICE_NUMBER_PATTERNS)
    dates = extract_dates(text)
    invoice_date = dates[0] if dates else None
    due_date = dates[1] if len(dates) > 1 else None
    total = _first_match(text, AMOUNT_PATTERNS)
    subtotal = _first_match(text, SUBTOTAL_PATTERNS)
    tax = _first_match(text, TAX_PATTERNS)
    vendor = _first_match(text, VENDOR_PATTERNS)
    customer = _first_match(text, CUSTOMER_PATTERNS)
    currency = extract_currency(text)
    address = extract_address(text)
    line_items = extract_line_items(text)

    return {
        "invoice_number": inv_num,
        "invoice_date": invoice_date,
        "due_date": due_date,
        "vendor_name": vendor,
        "vendor_address": address,
        "customer_name": customer,
        "total_amount": total,
        "subtotal": subtotal,
        "tax_amount": tax,
        "currency": currency,
        "line_items": line_items,
    }


# ── Step 6: Pandas Summary ─────────────────────────────────────────────────────
def build_dataframe(fields: dict) -> str:
    """Return a pandas DataFrame summary as JSON records."""
    summary = {k: v for k, v in fields.items() if k != "line_items"}
    df = pd.DataFrame([summary])
    return df.to_json(orient="records")


# ── Main Pipeline ──────────────────────────────────────────────────────────────
async def process_invoice(
    file_bytes: bytes,
    filename: str,
    engine: str = "auto",
) -> InvoiceData:
    ext = Path(filename).suffix.lower()

    # Convert to list of OpenCV images
    if ext == ".pdf":
        images = pdf_to_images(file_bytes)
    elif ext in (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"):
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Cannot decode image file.")
        images = [img]
    else:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    if not images:
        raise HTTPException(422, "No pages could be extracted from the file.")

    # OCR
    raw_text, confidence, engine_used = extract_text_from_images(images, engine)

    # Clean
    clean = clean_text(raw_text)

    # Extract fields
    fields = parse_invoice_fields(clean)

    # Pandas (stored for logging; returned in response)
    _ = build_dataframe(fields)

    return InvoiceData(
        **fields,
        raw_text=clean,
        ocr_engine=engine_used,
        confidence=confidence,
        pages_processed=len(images),
    )


# ── API Routes ─────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <html><head><title>Invoice OCR API</title></head>
    <body style='font-family:monospace;padding:2rem;'>
    <h2>📄 Invoice OCR API</h2>
    <p>POST an invoice to <code>/extract</code></p>
    <p><a href='/docs'>Swagger UI →</a></p>
    </body></html>
    """


@app.post("/extract", response_model=InvoiceData)
async def extract_invoice(
    file: UploadFile = File(..., description="Invoice PDF or image file"),
    engine: str = Query(
        "auto",
        description="OCR engine: 'tesseract', 'easyocr', or 'auto' (picks best confidence)",
    ),
):
    """
    **Upload an invoice and extract structured data.**

    Flow:
    1. Convert PDF pages → images (PyMuPDF)
    2. Preprocess images (OpenCV: grayscale, deskew, denoise, threshold)
    3. OCR text extraction (pytesseract + EasyOCR)
    4. Clean extracted text (regex)
    5. Field extraction (regex patterns)
    6. Return structured JSON
    """
    contents = await file.read()
    if not contents:
        raise HTTPException(400, "Empty file uploaded.")

    result = await process_invoice(contents, file.filename, engine)
    return result


@app.post("/extract/batch")
async def extract_batch(
    files: list[UploadFile] = File(...),
    engine: str = Query("auto"),
):
    """Process multiple invoices and return a list of results."""
    results = []
    for f in files:
        try:
            contents = await f.read()
            data = await process_invoice(contents, f.filename, engine)
            results.append({"file": f.filename, "status": "ok", "data": data.dict()})
        except Exception as e:
            results.append({"file": f.filename, "status": "error", "message": str(e)})

    # Also build a combined pandas DataFrame
    records = [r["data"] for r in results if r["status"] == "ok"]
    df = pd.DataFrame(records) if records else pd.DataFrame()
    df_summary = df.drop(columns=["raw_text", "line_items"], errors="ignore").to_dict(
        orient="records"
    )

    return JSONResponse({"results": results, "dataframe_summary": df_summary})


@app.get("/health")
async def health():
    tess_ok = False
    try:
        pytesseract.get_tesseract_version()
        tess_ok = True
    except Exception:
        pass
    return {
        "status": "ok",
        "tesseract": tess_ok,
        "easyocr": True,
        "pymupdf_version": fitz.version[0],
        "opencv_version": cv2.__version__,
    }
