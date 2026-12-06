import argparse
import io
import math
import os
import re
from collections import Counter
from pathlib import Path

import fitz
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

fitz.TOOLS.mupdf_display_errors(False)
fitz.TOOLS.mupdf_display_warnings(False)

ZERO_WIDTH_CHARS = ["\u200b", "\u200c", "\u200d", "\ufeff"]

FEATURE_COLUMNS = [
    "file_size_bytes",
    "eof_count",
    "trailing_bytes_after_eof",
    "trailing_bytes_ratio",
    "ws_trailing_lines",
    "ws_trailing_ratio",
    "xref_length",
    "suspicious_keyword_count",
    "high_entropy_stream_count",
    "max_non_image_stream_entropy",
    "mean_stream_entropy",
    "zero_width_char_count",
    "zero_width_ratio",
    "page_count",
    "embedded_image_count",
]


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_pdf_features(pdf_bytes: bytes) -> dict:
    file_size = max(len(pdf_bytes), 1)
    eof_matches = [m.end() for m in re.finditer(rb"%%EOF\s*", pdf_bytes)]
    eof_count = len(eof_matches)
    trailing_bytes = len(pdf_bytes) - eof_matches[-1] if eof_matches else len(pdf_bytes)

    lines = pdf_bytes.split(b"\n")
    ws_lines = sum(
        1 for ln in lines if ln.rstrip(b"\r").endswith((b" ", b"\t")) and len(ln.strip()) > 0
    )

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    xref_len = doc.xref_length()
    suspicious_keywords = [
        b"/JS", b"/JavaScript", b"/OpenAction", b"/Launch", b"/EmbeddedFiles", b"/RichMedia", b"/AA"
    ]

    kw_hits = 0
    high_ent_streams = 0
    stream_entropies = []
    non_img_entropies = []

    for xref in range(1, xref_len):
        try:
            obj_str = doc.xref_object(xref, compressed=False).encode("latin-1", errors="ignore")
        except Exception:
            continue

        kw_hits += sum(1 for kw in suspicious_keywords if kw in obj_str)

        if doc.xref_is_stream(xref):
            try:
                raw_stream = doc.xref_stream_raw(xref)
                ent = shannon_entropy(raw_stream)
                stream_entropies.append(ent)
                if b"/Subtype /Image" not in obj_str:
                    non_img_entropies.append(ent)
                    if ent > 7.85 and len(raw_stream) > 256:
                        high_ent_streams += 1
            except Exception:
                pass

    zw_count = 0
    total_chars = 0
    img_xrefs = set()
    for page_idx in range(len(doc)):
        try:
            txt = doc[page_idx].get_text("text")
            total_chars += len(txt)
            zw_count += sum(1 for ch in txt if ch in ZERO_WIDTH_CHARS)
        except Exception:
            pass
        try:
            for img_info in doc.get_page_images(page_idx):
                img_xrefs.add(img_info[0])
        except Exception:
            pass

    return {
        "file_size_bytes": float(file_size),
        "eof_count": float(eof_count),
        "trailing_bytes_after_eof": float(trailing_bytes),
        "trailing_bytes_ratio": float(trailing_bytes / file_size),
        "ws_trailing_lines": float(ws_lines),
        "ws_trailing_ratio": float(ws_lines / max(len(lines), 1)),
        "xref_length": float(xref_len),
        "suspicious_keyword_count": float(kw_hits),
        "high_entropy_stream_count": float(high_ent_streams),
        "max_non_image_stream_entropy": float(max(non_img_entropies, default=0.0)),
        "mean_stream_entropy": float(np.mean(stream_entropies)) if stream_entropies else 0.0,
        "zero_width_char_count": float(zw_count),
        "zero_width_ratio": float(zw_count / max(total_chars, 1)),
        "page_count": float(len(doc)),
        "embedded_image_count": float(len(img_xrefs)),
    }


def make_synthetic_clean_pdf(rng: np.random.Generator) -> bytes:
    doc = fitz.open()
    num_pages = int(rng.integers(1, 5))
    sample_sentences = [
        "Forensic document analysis examines structural metadata, cross-reference tables, and object streams.",
        "Digital watermarking embeds robust ownership identifiers across carrier media without visual distortion.",
        "Standard PDF documents terminate cleanly after the startxref byte offset and final EOF marker.",
        "Incremental updates append modified object definitions while preserving earlier revision histories.",
    ]
    for _ in range(num_pages):
        page = doc.new_page()
        y = 72
        for _ in range(int(rng.integers(6, 16))):
            line = " ".join(rng.choice(sample_sentences, size=2))
            page.insert_text((72, y), line, fontsize=10)
            y += 22
    buf = io.BytesIO()
    doc.save(buf, garbage=3, deflate=True)
    return buf.getvalue()


def inject_eof_payload(pdf_bytes: bytes, rng: np.random.Generator) -> bytes:
    return pdf_bytes + b"\n" + os.urandom(int(rng.integers(64, 2048)))


def inject_whitespace_stego(pdf_bytes: bytes, rng: np.random.Generator) -> bytes:
    """Appends trailing whitespace ONLY outside binary stream...endstream blocks."""
    lines = pdf_bytes.split(b"\n")
    out = []
    in_stream = False
    for ln in lines:
        stripped = ln.strip()
        if stripped.endswith(b"stream") and not stripped.endswith(b"endstream"):
            in_stream = True
            out.append(ln)
            continue
        if stripped.startswith(b"endstream"):
            in_stream = False
            out.append(ln)
            continue

        if not in_stream and len(stripped) > 0 and rng.random() < 0.35:
            pad = b"".join(rng.choice([b" ", b"\t"], size=int(rng.integers(1, 5))))
            out.append(ln.rstrip(b"\r") + pad)
        else:
            out.append(ln)
    return b"\n".join(out)


def inject_zero_width_stego(pdf_bytes: bytes, rng: np.random.Generator) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    secret_bits = "".join(rng.choice(ZERO_WIDTH_CHARS, size=int(rng.integers(40, 180))))
    doc[0].insert_text((72, 750), f"Ref:{secret_bits}", fontsize=8)
    buf = io.BytesIO()
    doc.save(buf, incremental=False, deflate=True)
    return buf.getvalue()


def inject_high_entropy_stream(pdf_bytes: bytes, rng: np.random.Generator) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    xref = doc.get_new_xref()
    payload = os.urandom(int(rng.integers(512, 2048)))
    doc.update_object(xref, f"<< /Type /EmbeddedStego /Length {len(payload)} >>")
    doc.update_stream(xref, payload, compress=False)
    buf = io.BytesIO()
    doc.save(buf, deflate=True)
    return buf.getvalue()


def build_and_train(clean_dir: str | None, num_synthetic: int, out_dir: str, seed: int = 42):
    rng = np.random.default_rng(seed)
    base_pdfs: list[tuple[str, bytes]] = []

    if clean_dir and Path(clean_dir).exists():
        for idx, p in enumerate(sorted(Path(clean_dir).glob("*.pdf"))):
            try:
                raw = p.read_bytes()
                doc = fitz.open(stream=raw, filetype="pdf")
                if len(doc) > 0:
                    base_pdfs.append((f"real_{idx:04d}", raw))
            except Exception:
                continue

    while len(base_pdfs) < num_synthetic:
        idx = len(base_pdfs)
        base_pdfs.append((f"synth_{idx:04d}", make_synthetic_clean_pdf(rng)))

    rows = []
    injectors = [
        ("eof_tail", inject_eof_payload),
        ("whitespace", inject_whitespace_stego),
        ("zero_width", inject_zero_width_stego),
        ("entropy_stream", inject_high_entropy_stream),
    ]

    for group_id, clean_bytes in base_pdfs:
        try:
            feat_clean = extract_pdf_features(clean_bytes)
            feat_clean.update({"label": 0, "technique": "clean", "group_id": group_id})
            rows.append(feat_clean)

            chosen = rng.choice(len(injectors), size=2, replace=False)
            for idx in chosen:
                tech_name, fn = injectors[idx]
                stego_bytes = fn(clean_bytes, rng)
                feat_stego = extract_pdf_features(stego_bytes)
                feat_stego.update({"label": 1, "technique": tech_name, "group_id": group_id})
                rows.append(feat_stego)
        except Exception:
            continue

    df = pd.DataFrame(rows)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(gss.split(df, df["label"], groups=df["group_id"]))

    X_train, y_train = df.iloc[train_idx][FEATURE_COLUMNS], df.iloc[train_idx]["label"]
    X_test, y_test = df.iloc[test_idx][FEATURE_COLUMNS], df.iloc[test_idx]["label"]

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print(f"Trained on {len(df)} samples ({df['group_id'].nunique()} unique base PDFs)")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print("\nTest Classification Report:")
    print(classification_report(y_test, preds, target_names=["clean", "stego"], digits=4))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path / "pdf_features_dataset.csv", index=False)
    joblib.dump({"model": clf, "feature_columns": FEATURE_COLUMNS}, out_path / "pdf_rf.joblib")
    print(f"Saved model artifact to {out_path / 'pdf_rf.joblib'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", default="data/raw_pdfs")
    parser.add_argument("--num-synthetic", type=int, default=150)
    parser.add_argument("--out-dir", default="outputs/pdf_model")
    args = parser.parse_args()
    build_and_train(args.clean_dir, args.num_synthetic, args.out_dir)
