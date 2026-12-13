import re
import sys

import numpy as np
import pdfplumber
import pytesseract
from PIL import Image, ImageFilter

# On Windows, uncomment and check this path if Tesseract is not found
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def clean(image):
    """Remove shadows and uneven lighting from a photographed page."""
    gray = image.convert("L")
    light = gray.filter(ImageFilter.GaussianBlur(30))
    flat = np.asarray(gray, float) / np.maximum(np.asarray(light, float), 1) * 255
    return Image.fromarray(np.clip(flat, 0, 255).astype(np.uint8))


def read_scan(image):
    """OCR the page, dropping words and lines Tesseract is unsure about."""
    d = pytesseract.image_to_data(clean(image), output_type=pytesseract.Output.DICT)
    lines = {}
    for i, word in enumerate(d["text"]):
        if word.strip():
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lines.setdefault(key, []).append((word, float(d["conf"][i])))
    kept = []
    for words in lines.values():
        tag = any(re.search(r"[\[{]\d|\d[\]}]|(?i:marks)", w) for w, _ in words)
        if tag or np.mean([c for _, c in words]) >= 60:
            line = " ".join(w for w, c in words if c >= 35 or tag)
            unsure = np.mean([c for _, c in words]) < 80
            kept.append(line + " ¤" if unsure else line)  # ¤ marks a doubtful line
    return "\n".join(kept)


def ocr(image):
    """Plain OCR for good scans; cleaned and filtered OCR for poor photos."""
    d = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    conf = [float(c) for c, w in zip(d["conf"], d["text"]) if w.strip()]
    if conf and np.mean(conf) >= 70:
        return pytesseract.image_to_string(image)
    return read_scan(image)


def pdf_to_text(path):
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if len(text.strip()) < 50:  # almost no text: likely a scan
                text = ocr(page.to_image(resolution=300).original)
            pages.append(text)
    return "\n".join(pages)


if __name__ == "__main__":
    print(pdf_to_text(sys.argv[1]))
