# 📄 Invoice OCR + Data Extraction API

A FastAPI service that extracts structured data from invoice PDFs and images using
**pytesseract**, **EasyOCR**, **OpenCV**, **PyMuPDF**, **regex**, and **pandas**.

---

## Architecture / Flowchart

```
Upload Invoice (PDF / Image)
        │
        ▼
┌──────────────────────┐
│  PyMuPDF (fitz)      │  PDF → per-page PNG images (2× DPI)
│  cv2.imdecode        │  Image → numpy array
└──────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│  OpenCV Preprocessing                    │
│  1. Grayscale conversion                 │
│  2. Deskew  (minAreaRect)                │
│  3. Denoise (fastNlMeansDenoising)       │
│  4. Adaptive threshold                   │
│  5. Morphological opening               │
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│  OCR Text Extraction                     │
│  ┌─────────────────┐ ┌────────────────┐  │
│  │  pytesseract    │ │   EasyOCR      │  │
│  │  OEM 3 / PSM 6  │ │   (LSTM, EN)   │  │
│  └────────┬────────┘ └───────┬────────┘  │
│           └────────┬─────────┘           │
│           Auto-select by confidence      │
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│  Clean Extracted Text                    │
│  • Strip non-printable chars             │
│  • Normalize whitespace                  │
│  • Collapse excess newlines              │
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│  Regex / AI Field Extraction             │
│  • Invoice number                        │
│  • Invoice date / Due date               │
│  • Vendor name & address                 │
│  • Customer / Bill-to name               │
│  • Total, Subtotal, Tax amounts          │
│  • Currency detection                    │
│  • Line items (qty × unit price)         │
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│  Pandas DataFrame (summary / batch)      │
└──────────────────────────────────────────┘
        │
        ▼
   Return JSON Data
```

---

## Quick Start

### 1. Install dependencies

```bash
# Ubuntu/Debian — install Tesseract first
sudo apt-get install tesseract-ocr tesseract-ocr-eng

cd invoice_ocr
pip install -r requirements.txt
```

### 2. Run the server

```bash
uvicorn main:app --reload --port 8000
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

### 3. Run the local test (no server needed)

```bash
python test_ocr.py
```

### 4. Docker

```bash
docker build -t invoice-ocr .
docker run -p 8000:8000 invoice-ocr
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/extract` | Extract data from a single invoice |
| `POST` | `/extract/batch` | Process multiple invoices, returns DataFrame |
| `GET`  | `/health` | Library version check |
| `GET`  | `/docs` | Swagger UI |

### `/extract` — query params

| Param | Values | Default | Description |
|-------|--------|---------|-------------|
| `engine` | `auto`, `tesseract`, `easyocr` | `auto` | OCR engine to use |

### Example cURL

```bash
curl -X POST "http://localhost:8000/extract?engine=auto" \
  -F "file=@invoice.pdf"
```

### Example Response

```json
{
  "invoice_number": "INV-2024-00842",
  "invoice_date": "15/06/2024",
  "due_date": "30/06/2024",
  "vendor_name": "ACME Corp Ltd.",
  "vendor_address": "123 Business Ave, New York 10001",
  "customer_name": "Wayne Enterprises",
  "total_amount": "$1,754.89",
  "subtotal": "$1,624.90",
  "tax_amount": "$129.99",
  "currency": "USD",
  "line_items": [
    { "description": "Widget Pro", "quantity": 10, "unit_price": "99.99", "total": "999.90" },
    { "description": "Service Plan", "quantity": 1, "unit_price": "250.00", "total": "250.00" }
  ],
  "raw_text": "...",
  "ocr_engine": "easyocr (auto)",
  "confidence": 91.4,
  "pages_processed": 1
}
```

---

## Library Roles

| Library | Role |
|---------|------|
| **FastAPI** | REST API, file upload, batch endpoints |
| **pytesseract** | Tesseract OCR wrapper (LSTM engine) |
| **EasyOCR** | Deep-learning OCR (CRAFT + CRNN) |
| **OpenCV** | Grayscale, deskew, denoise, threshold, morphology |
| **PyMuPDF** | PDF → high-res PNG page rendering |
| **re (regex)** | Invoice field pattern matching |
| **pandas** | DataFrame summary for batch results |

---

## Supported File Types

`PDF`, `PNG`, `JPG/JPEG`, `TIFF`, `BMP`, `WEBP`
