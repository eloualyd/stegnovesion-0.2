import io
import math
import re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

fitz.TOOLS.mupdf_display_errors(False)
fitz.TOOLS.mupdf_display_warnings(False)

ZERO_WIDTH_CHARS = {"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060"}


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def detect_payload_type(data: bytes) -> str:
    """Identifies the likely nature of extracted/trailing hidden bytes."""
    if not data:
        return "Empty"
    if data.startswith(b"PK\x03\x04"):
        return "ZIP Archive / DOCX / JAR"
    if data.startswith(b"%PDF"):
        return "Embedded PDF Document"
    if data.startswith(b"\x89PNG"):
        return "Embedded PNG Image"
    if data.startswith(b"\xff\xd8\xff"):
        return "Embedded JPEG Image"
    if data.startswith(b"Rar!"):
        return "RAR Archive"
    if data.startswith(b"\x1f\x8b"):
        return "GZIP Compressed Stream"
    if data.startswith(b"Salted__"):
        return "OpenSSL Encrypted Blob (AES/DES)"
    printable = sum(1 for b in data[:256] if 32 <= b <= 126 or b in (9, 10, 13))
    ratio = printable / max(len(data[:256]), 1)
    if ratio > 0.85:
        preview = data[:64].decode("ascii", errors="replace").replace("\n", " ")
        return f"Plaintext / Base64 / ASCII Payload (preview: {preview!r})"
    ent = shannon_entropy(data)
    if ent > 7.6:
        return f"High-Entropy Encrypted or Compressed Binary (H={ent:.2f} bits/B)"
    return f"Raw Binary Data (H={ent:.2f} bits/B)"


def analyze_pdf_bytes(
    pdf_bytes: bytes,
    image_model=None,
    image_labels: list[str] | None = None,
) -> dict:
    detections = []

    # 1. Post-%%EOF Trailer Injection (Classic EOF Append / Stego-Append)
    eof_matches = [m.end() for m in re.finditer(rb"%%EOF[ \t]*\r?\n?", pdf_bytes)]
    eof_count = len(eof_matches)
    last_eof_end = eof_matches[-1] if eof_matches else 0
    trailing_bytes = len(pdf_bytes) - last_eof_end if eof_matches else len(pdf_bytes)

    if eof_count == 0:
        detections.append({
            "signature": "Malformed PDF / Missing %%EOF Trailer",
            "tool_family": "Structural Truncation or Raw Append",
            "confidence": 0.85,
            "location": "End of File",
            "payload_nature": detect_payload_type(pdf_bytes[-512:]),
            "evidence": "No %%EOF marker found anywhere in file.",
            "extract_hint": "xxd target.pdf | tail -n 30",
        })
    elif trailing_bytes > 4:  # Ignore benign trailing newlines
        trailing_blob = pdf_bytes[last_eof_end:]
        detections.append({
            "signature": "EOF Trailer Append Steganography",
            "tool_family": "EOF Append / Raw Byte Concatenation",
            "confidence": 0.99,
            "location": f"Byte offset {last_eof_end} (after final %%EOF)",
            "payload_nature": f"{trailing_bytes} bytes — {detect_payload_type(trailing_blob)}",
            "evidence": f"Found {trailing_bytes} non-PDF bytes appended past final %%EOF marker.",
            "extract_hint": f"dd if=target.pdf bs=1 skip={last_eof_end} of=extracted_payload.bin",
        })

    # 2. wbStego Whitespace Encoding (Requires mixed space+tab bit patterns outside binary streams)
    lines = pdf_bytes.split(b"\n")
    mixed_ws_lines = 0
    in_stream = False
    for ln in lines:
        stripped = ln.strip()
        if stripped.endswith(b"stream") and not stripped.endswith(b"endstream"):
            in_stream = True
            continue
        if stripped.startswith(b"endstream"):
            in_stream = False
            continue
        if in_stream or len(stripped) == 0:
            continue

        stripped_r = ln.rstrip(b"\r")
        trailing_ws = stripped_r[len(stripped_r.rstrip(b" \t")) :]
        if len(trailing_ws) >= 2 and (b"\t" in trailing_ws):
            mixed_ws_lines += 1

    if mixed_ws_lines >= 12:
        detections.append({
            "signature": "Whitespace Bit-Encoding Steganography",
            "tool_family": "wbStego / SNOW-style Line-End Encoding",
            "confidence": 0.94,
            "location": f"{mixed_ws_lines} PDF structure lines",
            "payload_nature": f"~{mixed_ws_lines // 8} bytes encoded in trailing space/tab sequences",
            "evidence": f"{mixed_ws_lines} non-stream lines contain trailing tab+space bit patterns.",
            "extract_hint": "wbStego4open (PDF mode) or decode trailing [ \\t]+ bit sequences per line",
        })

    # 3. Structural Object Graph, Embedded Files & Unfiltered High-Entropy Streams
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    xref_len = doc.xref_length()
    embedded_files = []
    uncompressed_high_entropy = []

    for xref in range(1, xref_len):
        try:
            obj_str = doc.xref_object(xref, compressed=False).encode("latin-1", errors="ignore")
        except Exception:
            continue

        if b"/EmbeddedFile" in obj_str or b"/Filespec" in obj_str:
            embedded_files.append(xref)

        if doc.xref_is_stream(xref):
            has_filter = b"/Filter" in obj_str
            is_known_media = any(
                k in obj_str for k in (b"/Subtype /Image", b"/FontFile", b"/Subtype /Type1C", b"/Metadata")
            )
            if not has_filter and not is_known_media:
                try:
                    raw_stream = doc.xref_stream_raw(xref)
                    ent = shannon_entropy(raw_stream)
                    if len(raw_stream) >= 128 and ent > 7.5:
                        uncompressed_high_entropy.append((xref, len(raw_stream), ent, detect_payload_type(raw_stream)))
                except Exception:
                    pass

    if embedded_files:
        detections.append({
            "signature": "PDF Embedded File Stream (/EmbeddedFile)",
            "tool_family": "PDF Attachment / Carrier Stream",
            "confidence": 0.92,
            "location": f"xref objects {embedded_files}",
            "payload_nature": "Embedded binary/document stream inside PDF container",
            "evidence": f"Found {len(embedded_files)} /EmbeddedFile object(s) in xref table.",
            "extract_hint": f"mutool extract target.pdf  (or inspect xref {embedded_files[0]})",
        })

    for xref, size, ent, ptype in uncompressed_high_entropy:
        detections.append({
            "signature": "Unfiltered High-Entropy Stream Injection",
            "tool_family": "Custom PDF Stream Steganography",
            "confidence": 0.91,
            "location": f"xref object {xref} ({size} bytes)",
            "payload_nature": ptype,
            "evidence": f"Stream at xref {xref} has no compression /Filter yet exhibits entropy {ent:.3f} bits/byte.",
            "extract_hint": f"mutool show target.pdf {xref} > stream_{xref}.bin",
        })

    # 4. Zero-Width Unicode Steganography (zwsp / Unicode Stego)
    zw_total = 0
    for page in doc:
        try:
            txt = page.get_text("text")
            zw_total += sum(1 for ch in txt if ch in ZERO_WIDTH_CHARS)
        except Exception:
            pass

    if zw_total >= 8:
        detections.append({
            "signature": "Zero-Width Unicode Character Steganography",
            "tool_family": "zwsp-steg / Unicode Text Steganography",
            "confidence": 0.97,
            "location": "Document Text Layer",
            "payload_nature": f"~{zw_total // 8} bytes encoded via U+200B/U+200C/U+200D",
            "evidence": f"Found {zw_total} invisible zero-width Unicode codepoints in extracted text.",
            "extract_hint": "Extract U+200B..U+200D codepoints from page text and decode binary",
        })

    # 5. Embedded Image Steganalysis (Cross-Modal Raster Inspection)
    embedded_image_results = []
    seen_xrefs = set()
    for page_num in range(len(doc)):
        for img_info in doc.get_page_images(page_num):
            img_xref = img_info[0]
            if img_xref in seen_xrefs:
                continue
            seen_xrefs.add(img_xref)

            base_img = doc.extract_image(img_xref)
            if not base_img or not base_img.get("image"):
                continue

            raw_img_bytes = base_img["image"]
            pil_img = Image.open(io.BytesIO(raw_img_bytes))
            entry = {
                "xref": img_xref,
                "page": page_num + 1,
                "format": base_img.get("ext", "").upper(),
                "dimensions": f"{pil_img.width}x{pil_img.height}",
            }

            if image_model is not None and pil_img.width >= 64 and pil_img.height >= 64:
                pred = image_model.predict_pil(pil_img, labels=image_labels)
                entry["steganalysis"] = pred
                if pred["is_stego"] and pred["stego_probability"] >= 0.70:
                    detections.append({
                        "signature": f"Embedded Image Steganography ({pred['predicted_algorithm']})",
                        "tool_family": pred["predicted_algorithm"],
                        "confidence": pred["stego_probability"],
                        "location": f"Page {page_num + 1}, Image xref {img_xref} ({entry['format']} {entry['dimensions']})",
                        "payload_nature": f"Pixel/DCT domain payload ({pred['predicted_algorithm']})",
                        "evidence": f"Embedded image flagged at {pred['stego_probability']:.1%} confidence.",
                        "extract_hint": f"pdfimages -all target.pdf extracted_img && inspect image #{img_xref}",
                    })

            embedded_image_results.append(entry)

    # 6. Trained PDF Structural Random Forest (outputs/pdf_model/pdf_rf.joblib)
    rf_prob = None
    rf_path = Path("outputs/pdf_model/pdf_rf.joblib")
    if rf_path.exists():
        try:
            import joblib
            import pandas as pd
            from src.pdf_forensics.train_pdf_model import FEATURE_COLUMNS, extract_pdf_features

            bundle = joblib.load(rf_path)
            feats = extract_pdf_features(pdf_bytes)
            rf_prob = float(bundle["model"].predict_proba(pd.DataFrame([feats])[FEATURE_COLUMNS])[0, 1])
            if rf_prob >= 0.70:
                detections.append({
                    "signature": "Statistical PDF Structural Anomaly (Random Forest Classifier)",
                    "tool_family": "PDF Structural / Stream / Metadata Steganography",
                    "confidence": round(rf_prob, 4),
                    "location": "Document-wide structural feature profile",
                    "payload_nature": f"Anomalous PDF object/stream/whitespace distribution (RF score {rf_prob:.1%})",
                    "evidence": f"Random Forest classifier flagged document at {rf_prob:.1%} probability.",
                    "extract_hint": "pdf-parser.py target.pdf  (or mutool show target.pdf trailer)",
                })
        except Exception:
            pass

    if detections:
        top = max(detections, key=lambda d: d["confidence"])
        verdict = "STEGO SIGNATURE IDENTIFIED"
        risk_score = round(top["confidence"], 4)
        primary_signature = top["signature"]
        primary_tool = top["tool_family"]
    else:
        verdict = "CLEAN — NO STEGO SIGNATURE FOUND"
        risk_score = round(rf_prob, 4) if rf_prob is not None else 0.0
        primary_signature = "None (Standard PDF Structure)"
        primary_tool = "N/A"

    return {
        "verdict": verdict,
        "is_stego": len(detections) > 0,
        "confidence": risk_score,
        "primary_signature": primary_signature,
        "likely_tool_or_method": primary_tool,
        "detections": detections,
        "summary": {
            "pages": len(doc),
            "xref_objects": xref_len,
            "eof_markers": eof_count,
            "trailing_bytes_after_eof": trailing_bytes,
            "zero_width_chars": zw_total,
            "embedded_images_scanned": len(embedded_image_results),
            "rf_stego_probability": round(rf_prob, 4) if rf_prob is not None else None,
        },
        "embedded_images": embedded_image_results,
    }
