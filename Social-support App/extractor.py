import pytesseract
from PIL import Image
import pdfplumber
import re
import pandas as pd
from io import BytesIO

def ocr_image_bytes(image_bytes):
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    text = pytesseract.image_to_string(img)
    return text

def extract_text_from_pdf_bytes(pdf_bytes):
    text = []
    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)

def parse_bank_statement_text(text):
    # very simple heuristic parsing for demonstration
    # look for transactions lines with date and amount
    lines = text.splitlines()
    # find numeric amounts
    amounts = []
    for line in lines:
        m = re.findall(r"([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)", line)
        if m:
            amounts += m
    return {"raw_lines": lines, "amount_samples": amounts[:10]}

def extract_emirates_id(text):
    # simple regex for sample ID patterns — replace with correct pattern
    m = re.search(r"\b([0-9]{3}\s?[0-9]{4}\s?[0-9]{7})\b", text)
    return m.group(1) if m else None

def summarize_documents(file_objs):
    """
    file_objs: list of (filename, bytes)
    returns dict of extracted text and mini-parsed content
    """
    results = {}
    for name, b in file_objs:
        lower = name.lower()
        try:
            if lower.endswith(".pdf"):
                txt = extract_text_from_pdf_bytes(b)
            elif lower.endswith((".png", ".jpg", ".jpeg", ".tiff")):
                txt = ocr_image_bytes(b)
            else:
                # fallback assume text
                txt = b.decode("utf-8", errors="ignore")
        except Exception as e:
            txt = f"[error extracting: {e}]"
        parsed = {}
        if "bank" in lower:
            parsed = parse_bank_statement_text(txt)
        if "emirates" in lower or "id" in lower:
            parsed["emirates_id"] = extract_emirates_id(txt)
        results[name] = {"text": txt[:2000], "parsed": parsed}
    return results