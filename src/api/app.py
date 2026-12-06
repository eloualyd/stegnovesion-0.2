import io
import os
import struct

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image

from src.inference.predictor import StegoVisionPredictor
from src.pdf_forensics.analyzer import analyze_pdf_bytes, detect_payload_type

Image.MAX_IMAGE_PIXELS = 25_000_000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

SPATIAL_MODEL_PATH = os.getenv("STEGO_SPATIAL_MODEL", "outputs/lgbm_spatial.joblib")
JPEG_MODEL_PATH = os.getenv("STEGO_JPEG_MODEL", "outputs/lgbm_jpeg.joblib")
PDF_MODEL_PATH = os.getenv("STEGO_PDF_MODEL", "outputs/pdf_model/pdf_rf.joblib")

app = FastAPI(title="StegoVision-AI v2.1 Forensic Suite", version="2.1.0")

predictor = StegoVisionPredictor(
    spatial_model_path=SPATIAL_MODEL_PATH,
    jpeg_model_path=JPEG_MODEL_PATH,
    pdf_model_path=PDF_MODEL_PATH,
)

TOOL_MAP = {
    "lsb_replacement": {
        "sig": "Sequential / Random LSB Replacement (Spatial Bit-Plane 0)",
        "tools": "OpenStego / StegSolve / zsteg (b1,rgb,lsb) / Python PIL LSB",
        "hint": "zsteg -a image.png  (or extract bit-plane 0 of R/G/B channels)",
    },
    "lsb_matching": {
        "sig": "LSB Matching (±1 Pixel Intensity Perturbation)",
        "tools": "LSB-Matching / StegoHide-Spatial / ±1 Spatial Embedder",
        "hint": "Requires known PRNG seed or steganalysis key recovery",
    },
    "adaptive_spatial": {
        "sig": "Content-Adaptive Spatial Steganography (Edge-Weighted ±1)",
        "tools": "HILL / WOW / S-UNIWARD / Edge-Adaptive Spatial Embedder",
        "hint": "Inspect high-gradient texture boundaries; payload key required for extraction",
    },
    "jpeg_steghide": {
        "sig": "JPEG Quantized DCT Coefficient Swap (Steghide Signature)",
        "tools": "Steghide / JSteg / OutGuess (Quantized AC Parity Perturbation)",
        "hint": "steghide extract -sf image.jpg  (or stegseek image.jpg wordlist.txt)",
    },
}


def progressive_lsb_scan(arr: np.ndarray) -> dict:
    """Scan progressive pixel prefixes and RGB channels for Pair-of-Values equalization."""
    _, _, c = arr.shape
    flat_rgb = arr.reshape(-1)
    total_vals = len(flat_rgb)

    best_score = 0.0
    best_channel = "RGB interleaved"
    best_span = 0
    best_ascii_preview = ""

    prefix_sizes = [384, 1536, 6144, 24576, total_vals]
    candidates = [("RGB interleaved", flat_rgb)] + [
        (f"Channel-{ch_name}", arr[:, :, idx].ravel())
        for idx, ch_name in enumerate(["R", "G", "B"][:c])
    ]

    for ch_label, stream in candidates:
        for n in prefix_sizes:
            if n > len(stream):
                continue
            seg = stream[:n]
            counts = np.bincount(seg, minlength=256).astype(np.float64)
            evens = counts[0::2]
            odds = counts[1::2]
            expected = (evens + odds) / 2.0
            valid = expected >= 4.0
            if np.sum(valid) < 8:
                continue

            norm_chi2 = float(np.mean(((evens[valid] - expected[valid]) ** 2) / expected[valid]))
            pov_conf = max(0.0, min(1.0, (1.15 - norm_chi2) / 0.95))

            lsb_bits = seg & 1
            bit_balance = 1.0 - abs(float(np.mean(lsb_bits)) - 0.5) * 2.0

            num_bytes = min(len(lsb_bits) // 8, 128)
            packed = np.packbits(lsb_bits[: num_bytes * 8]).tobytes()
            printable = sum(1 for b in packed if 32 <= b <= 126 or b in (9, 10, 13))
            ascii_ratio = printable / max(len(packed), 1)

            combined = pov_conf * (0.7 + 0.3 * bit_balance)
            if ascii_ratio > 0.80 and len(packed) >= 16:
                combined = max(combined, 0.95)

            if combined > best_score:
                best_score = combined
                best_channel = ch_label
                best_span = n
                if ascii_ratio > 0.70:
                    best_ascii_preview = packed[:48].decode("ascii", errors="replace")

    return {
        "lsb_confidence": round(best_score, 4),
        "channel": best_channel,
        "prefix_samples": best_span,
        "ascii_preview": best_ascii_preview,
    }


def inspect_image_forensics(raw: bytes, pil_img: Image.Image, filename: str = "upload") -> dict:
    detections = []
    file_format = "UNKNOWN"

    # 1. Container & Trailer Signature Inspection (PNG / JPEG / BMP / WEBP)
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        file_format = "PNG (Lossless Raster)"
        iend_idx = raw.find(b"IEND")
        if iend_idx != -1 and len(raw) > iend_idx + 8:
            trailing = raw[iend_idx + 8 :]
            if len(trailing) > 0:
                detections.append({
                    "signature": "PNG Post-IEND Trailer Append",
                    "tool_family": "EOF Append / StegSpy / File Concatenation",
                    "confidence": 0.99,
                    "location": f"Byte offset {iend_idx + 8} (after IEND CRC)",
                    "payload_nature": f"{len(trailing)} bytes — {detect_payload_type(trailing)}",
                    "extract_hint": f"dd if=image.png bs=1 skip={iend_idx + 8} of=hidden_payload.bin",
                })

        pos = 8
        while pos + 8 <= len(raw):
            chunk_len = struct.unpack(">I", raw[pos : pos + 4])[0]
            chunk_type = raw[pos + 4 : pos + 8]
            chunk_data = raw[pos + 8 : pos + 8 + chunk_len]
            if chunk_type in (b"tEXt", b"zTXt", b"iTXt") and chunk_len > 256:
                detections.append({
                    "signature": f"Oversized PNG {chunk_type.decode()} Metadata Chunk",
                    "tool_family": "PNG Metadata / ExifTool Payload Injection",
                    "confidence": 0.88,
                    "location": f"Chunk {chunk_type.decode()} at offset {pos} ({chunk_len} bytes)",
                    "payload_nature": detect_payload_type(chunk_data),
                    "extract_hint": "exiftool -b -all image.png  (or pngcheck -v image.png)",
                })
            if chunk_type == b"IEND":
                break
            pos += 12 + chunk_len

    elif raw.startswith(b"\xff\xd8\xff"):
        file_format = "JPEG (DCT Lossy)"
        eoi_idx = raw.rfind(b"\xff\xd9")
        if eoi_idx != -1 and len(raw) > eoi_idx + 2:
            trailing = raw[eoi_idx + 2 :]
            detections.append({
                "signature": "JPEG Post-EOI (0xFFD9) Trailer Append",
                "tool_family": "EOF Append / JPHS / Camouflage",
                "confidence": 0.99,
                "location": f"Byte offset {eoi_idx + 2} (after 0xFFD9 EOI)",
                "payload_nature": f"{len(trailing)} bytes — {detect_payload_type(trailing)}",
                "extract_hint": f"dd if=image.jpg bs=1 skip={eoi_idx + 2} of=hidden_payload.bin",
            })

        com_idx = raw.find(b"\xff\xfe")
        if com_idx != -1 and com_idx + 4 <= len(raw):
            seg_len = struct.unpack(">H", raw[com_idx + 2 : com_idx + 4])[0]
            com_data = raw[com_idx + 4 : com_idx + 2 + seg_len]
            if b"CREATOR: gd-jpeg" not in com_data and len(com_data) > 32:
                detections.append({
                    "signature": "JPEG COM (0xFFFE) Comment Segment Payload",
                    "tool_family": "rdjpgcom / ExifTool / Header Stego",
                    "confidence": 0.85,
                    "location": f"JPEG COM Marker at offset {com_idx} ({len(com_data)} bytes)",
                    "payload_nature": detect_payload_type(com_data),
                    "extract_hint": "rdjpgcom -verbose image.jpg  (or exiftool -Comment -b image.jpg)",
                })

    elif raw.startswith(b"BM"):
        file_format = "BMP (Uncompressed Bitmap)"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        file_format = "WEBP (Raster Container)"

    # 2. Progressive LSB Scanline Analysis + Dual-Domain Hybrid SRM/DCT Classifier
    arr = np.array(pil_img, dtype=np.uint8)
    lsb_res = progressive_lsb_scan(arr) if file_format.startswith(("PNG", "BMP")) else {"lsb_confidence": 0.0}
    ml_pred = predictor.predict_bytes(raw, filename=filename)

    algo = ml_pred["predicted_algorithm"]
    stego_prob = ml_pred["stego_probability"]

    if lsb_res["lsb_confidence"] >= 0.62:
        preview_note = f" | Decoded ASCII preview: {lsb_res['ascii_preview']!r}" if lsb_res.get("ascii_preview") else ""
        detections.append({
            "signature": "Spatial LSB Bit-Plane Replacement (Pair-of-Values Equalization)",
            "tool_family": "OpenStego / zsteg (b1,rgb,lsb,xy) / Python LSB Embedder",
            "confidence": lsb_res["lsb_confidence"],
            "location": f"{lsb_res['channel']} (first {lsb_res['prefix_samples']} samples of {pil_img.width}x{pil_img.height})",
            "payload_nature": f"Bit-plane 0 bitstream{preview_note}",
            "extract_hint": "zsteg -a image.png  (or unpack bit-plane 0 in scanline RGB order)",
        })

    if ml_pred["is_stego"] and stego_prob >= 0.55 and algo in TOOL_MAP:
        info = TOOL_MAP[algo]
        if not (algo == "lsb_replacement" and any("Spatial LSB" in d["signature"] for d in detections)):
            detections.append({
                "signature": info["sig"],
                "tool_family": info["tools"],
                "confidence": round(stego_prob, 4),
                "location": f"{pil_img.width}x{pil_img.height} {file_format} pixel/frequency matrix",
                "payload_nature": f"Embedded bitstream (SRM/DCT forensic confidence {stego_prob:.1%})",
                "extract_hint": info["hint"],
            })

    if detections:
        top = max(detections, key=lambda d: d["confidence"])
        verdict = "STEGO SIGNATURE IDENTIFIED"
        primary_sig = top["signature"]
        primary_tool = top["tool_family"]
        conf = top["confidence"]
    else:
        verdict = "CLEAN — NO STEGO SIGNATURE FOUND"
        primary_sig = "None (Natural Sensor / Compression Profile)"
        primary_tool = "N/A"
        conf = round(max(1.0 - stego_prob, 1.0 - lsb_res["lsb_confidence"]), 4)

    return {
        "verdict": verdict,
        "is_stego": len(detections) > 0,
        "modality": ml_pred["modality"],
        "file_format": file_format,
        "dimensions": f"{pil_img.width}x{pil_img.height}",
        "confidence": conf,
        "primary_signature": primary_sig,
        "likely_tool_or_method": primary_tool,
        "detections": detections,
        "lsb_scan": lsb_res,
        "srm_distribution": ml_pred["class_probabilities"],
        "inference_ms": ml_pred["inference_ms"],
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": {
            "spatial": SPATIAL_MODEL_PATH,
            "jpeg": JPEG_MODEL_PATH,
            "pdf": PDF_MODEL_PATH,
        },
        "image_classes": predictor.all_image_labels,
        "pdf_classes": predictor.pdf_bundle["labels"],
    }


@app.post("/predict")
async def predict_unified(file: UploadFile = File(...)):
    """Unified multi-modal endpoint accepting PNG, JPEG, BMP, WEBP, or PDF."""
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")
    try:
        return predictor.predict_bytes(raw, filename=file.filename or "upload.bin")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit.")
    try:
        img = Image.open(io.BytesIO(raw))
        img.verify()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    result = inspect_image_forensics(raw, img, filename=file.filename or "upload")
    result["filename"] = file.filename
    return result


@app.post("/analyze/pdf")
async def analyze_pdf(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 20 MB limit.")
    if not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

    result = analyze_pdf_bytes(raw, image_model=predictor, image_labels=predictor.all_image_labels)
    result["filename"] = file.filename
    return result


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>StegoVision-AI — Steganography Signature & Carrier Identifier</title>
  <style>
    :root {
      --bg: #090d16;
      --panel: #111827;
      --panel-2: #0d1320;
      --border: #1f2937;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --cyan: #22d3ee;
      --red: #f43f5e;
      --green: #10b981;
      --amber: #f59e0b;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      padding: 2rem 1rem 4rem;
    }
    .container { max-width: 960px; margin: 0 auto; }
    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px solid var(--border);
      padding-bottom: 1rem;
      margin-bottom: 1.75rem;
    }
    .topbar h1 {
      margin: 0;
      font-family: var(--mono);
      font-size: 1.35rem;
      color: var(--cyan);
      letter-spacing: -0.02em;
    }
    .topbar span { font-family: var(--mono); font-size: 0.8rem; color: var(--muted); }
    .dropzone-bar {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.25rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.85rem;
      align-items: center;
      margin-bottom: 1.5rem;
    }
    input[type="file"] {
      flex: 1;
      min-width: 240px;
      background: var(--panel-2);
      border: 1px solid #374151;
      color: var(--text);
      padding: 0.6rem 0.85rem;
      border-radius: 6px;
      font-family: var(--mono);
      font-size: 0.85rem;
    }
    button {
      background: var(--cyan);
      color: #042f2e;
      border: none;
      padding: 0.65rem 1.4rem;
      border-radius: 6px;
      font-weight: 700;
      font-family: var(--mono);
      font-size: 0.88rem;
      cursor: pointer;
    }
    button:hover { filter: brightness(1.08); }
    #status { font-family: var(--mono); font-size: 0.85rem; color: var(--amber); margin-bottom: 1rem; }
    .report { display: none; }
    .verdict-strip {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 1rem 1.25rem;
      border-radius: 8px;
      font-family: var(--mono);
      margin-bottom: 1.25rem;
    }
    .verdict-strip.stego { background: rgba(244, 63, 94, 0.12); border: 1px solid var(--red); }
    .verdict-strip.clean { background: rgba(16, 185, 129, 0.12); border: 1px solid var(--green); }
    .status-tag {
      font-weight: 800;
      padding: 0.25rem 0.6rem;
      border-radius: 4px;
      font-size: 0.85rem;
    }
    .stego .status-tag { background: var(--red); color: #fff; }
    .clean .status-tag { background: var(--green); color: #022c22; }
    .id-table {
      width: 100%;
      border-collapse: collapse;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      margin-bottom: 1.5rem;
      font-size: 0.9rem;
    }
    .id-table td {
      padding: 0.75rem 1rem;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    .id-table td:first-child {
      width: 230px;
      font-family: var(--mono);
      color: var(--muted);
      font-size: 0.82rem;
      text-transform: uppercase;
      background: var(--panel-2);
    }
    .id-table td:last-child { font-family: var(--mono); color: #f9fafb; }
    .hit-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-left: 4px solid var(--red);
      border-radius: 8px;
      padding: 1rem 1.2rem;
      margin-bottom: 1rem;
    }
    .hit-header {
      display: flex;
      justify-content: space-between;
      font-family: var(--mono);
      font-weight: 700;
      color: var(--cyan);
      margin-bottom: 0.5rem;
    }
    .hit-meta { font-size: 0.88rem; color: #d1d5db; margin: 0.25rem 0; }
    .cmd-box {
      margin-top: 0.65rem;
      background: #05080f;
      border: 1px solid #1f2937;
      padding: 0.55rem 0.8rem;
      border-radius: 5px;
      font-family: var(--mono);
      font-size: 0.82rem;
      color: #34d399;
    }
    details { margin-top: 1.25rem; }
    summary { font-family: var(--mono); font-size: 0.82rem; color: var(--muted); cursor: pointer; }
    pre {
      background: #05080f;
      border: 1px solid var(--border);
      padding: 1rem;
      border-radius: 8px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 0.8rem;
      color: #93c5fd;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <h1>StegoVision-AI // Stego Signature & Carrier Identifier</h1>
      <span>Auto-routes Image (PNG/JPEG/BMP/WEBP) & PDF</span>
    </div>

    <div class="dropzone-bar">
      <input type="file" id="targetFile" accept="image/*,.pdf,application/pdf" />
      <button onclick="identifyFile()">IDENTIFY STEGO SIGNATURE</button>
    </div>

    <div id="status"></div>
    <div id="report" class="report"></div>
  </div>

  <script>
    async function identifyFile() {
      const file = document.getElementById("targetFile").files[0];
      if (!file) return alert("Select an image or PDF file to inspect.");

      const statusEl = document.getElementById("status");
      const reportEl = document.getElementById("report");
      const isPdf = file.name.toLowerCase().endsWith(".pdf") || file.type === "application/pdf";
      const endpoint = isPdf ? "/analyze/pdf" : "/analyze/image";

      statusEl.textContent = `[+] Scanning ${file.name} (${(file.size / 1024).toFixed(1)} KB) for stego signatures and carrier artifacts...`;
      reportEl.style.display = "none";

      const fd = new FormData();
      fd.append("file", file);

      try {
        const res = await fetch(endpoint, { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Inspection failed");

        statusEl.textContent = "";
        const isStego = data.is_stego;
        const confPct = ((data.confidence || 0) * 100).toFixed(1);

        let hitsHtml = "";
        if (data.detections && data.detections.length > 0) {
          hitsHtml = `<h3 style="font-family:var(--mono);font-size:0.9rem;color:var(--muted);margin:1.25rem 0 0.75rem;">MATCHED STEGANOGRAPHY SIGNATURES (${data.detections.length})</h3>` +
            data.detections.map((d, i) => `
              <div class="hit-card">
                <div class="hit-header">
                  <span>#${i + 1} ${d.signature}</span>
                  <span>${(d.confidence * 100).toFixed(1)}% match</span>
                </div>
                <div class="hit-meta"><strong>Likely Tool / Algorithm:</strong> ${d.tool_family}</div>
                <div class="hit-meta"><strong>Carrier Location:</strong> ${d.location}</div>
                <div class="hit-meta"><strong>Payload Nature:</strong> ${d.payload_nature}</div>
                <div class="cmd-box">$ ${d.extract_hint}</div>
              </div>
            `).join("");
        }

        reportEl.innerHTML = `
          <div class="verdict-strip ${isStego ? "stego" : "clean"}">
            <div>
              <span class="status-tag">${data.verdict}</span>
              <span style="margin-left:0.75rem;font-size:0.88rem;">${data.filename}</span>
            </div>
            <div>Confidence: <strong>${confPct}%</strong></div>
          </div>

          <table class="id-table">
            <tr><td>Target File</td><td>${data.filename} (${data.file_format || (data.summary.pages + " pages PDF")})</td></tr>
            <tr><td>Detected Signature</td><td style="color:${isStego ? "var(--red)" : "var(--green)"};font-weight:700;">${data.primary_signature}</td></tr>
            <tr><td>Likely Tool / Algo</td><td>${data.likely_tool_or_method}</td></tr>
          </table>

          ${hitsHtml}

          <details>
            <summary>Raw Forensic Inspection Output (JSON)</summary>
            <pre>${JSON.stringify(data, null, 2)}</pre>
          </details>
        `;
        reportEl.style.display = "block";
      } catch (err) {
        statusEl.textContent = "[-] Error: " + err.message;
      }
    }
  </script>
</body>
</html>"""
