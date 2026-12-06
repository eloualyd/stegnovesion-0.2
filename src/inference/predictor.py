import io
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from src.features.srm_extractor import extract_features
import src.models.hybrid_stego  # noqa: F401 - required for unpickling HybridStegoEnsemble
from src.pdf_forensics.train_pdf_model import FEATURE_COLUMNS, extract_pdf_features

SPATIAL_FORMATS = {"PNG", "BMP", "WEBP", "TIFF", "PPM"}
JPEG_FORMATS = {"JPEG", "JPG", "MPO"}


class StegoVisionPredictor:
    """Unified multi-domain steganography & malicious-PDF detector."""

    def __init__(
        self,
        spatial_model_path: str | Path = "outputs/lgbm_spatial.joblib",
        jpeg_model_path: str | Path = "outputs/lgbm_jpeg.joblib",
        pdf_model_path: str | Path = "outputs/pdf_model/pdf_rf.joblib",
        pdf_feature_fn: Callable[[bytes], dict[str, float] | np.ndarray] | None = None,
        stego_threshold: float = 0.50,
    ):
        self.spatial_bundle = self._load_image_bundle(Path(spatial_model_path))
        self.jpeg_bundle = self._load_image_bundle(Path(jpeg_model_path))
        self.pdf_bundle = self._load_pdf_bundle(Path(pdf_model_path))
        self.pdf_feature_fn = pdf_feature_fn
        self.stego_threshold = float(stego_threshold)

    @property
    def all_image_labels(self) -> list[str]:
        seen = set()
        ordered = []
        for lbl in [*self.spatial_bundle["labels"], *self.jpeg_bundle["labels"]]:
            if lbl not in seen:
                seen.add(lbl)
                ordered.append(lbl)
        return ordered

    @staticmethod
    def _load_image_bundle(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Image model bundle not found: {path}")
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "model" not in bundle or "labels" not in bundle:
            raise ValueError(f"Invalid image model bundle format in {path}")
        return bundle

    @staticmethod
    def _load_pdf_bundle(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"PDF model path not found: {path}")

        model_file = path
        scaler = None
        feature_names: list[str] = list(FEATURE_COLUMNS)

        if path.is_dir():
            candidates = sorted(
                [p for p in path.iterdir() if p.suffix.lower() in {".joblib", ".pkl", ".pickle"}]
            )
            if not candidates:
                raise FileNotFoundError(f"No .joblib/.pkl model found inside {path}")

            primary = [p for p in candidates if "scaler" not in p.stem.lower() and "vec" not in p.stem.lower()]
            model_file = primary[0] if primary else candidates[0]

            for aux in candidates:
                if aux != model_file and "scaler" in aux.stem.lower():
                    scaler = joblib.load(aux)

            meta_file = path / "feature_names.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(meta, list):
                    feature_names = [str(x) for x in meta]

        loaded = joblib.load(model_file)
        if isinstance(loaded, dict) and "model" in loaded:
            model = loaded["model"]
            scaler = loaded.get("scaler", scaler)
            if loaded.get("feature_columns"):
                feature_names = [str(x) for x in loaded["feature_columns"]]
            raw_labels = loaded.get("labels")
        else:
            model = loaded
            raw_labels = getattr(model, "classes_", None)

        fitted_names = getattr(model, "feature_names_in_", None)
        if fitted_names is not None:
            feature_names = [str(x) for x in fitted_names]

        if raw_labels is not None:
            label_map = {"0": "clean", "1": "malicious_pdf"}
            labels = [label_map.get(str(lbl), str(lbl)) for lbl in raw_labels]
        else:
            labels = ["clean", "malicious_pdf"]

        return {
            "model": model,
            "scaler": scaler,
            "labels": labels,
            "feature_names": feature_names,
        }

    @staticmethod
    def _detect_modality(file_path: Path) -> tuple[str, str]:
        """Inspect magic bytes and PIL headers to prevent file-extension spoofing."""
        with open(file_path, "rb") as f:
            head = f.read(1024)

        if b"%PDF-" in head:
            return "pdf_document", "PDF"

        try:
            with Image.open(file_path) as im:
                fmt = (im.format or file_path.suffix.lstrip(".")).upper()
        except Exception as exc:
            raise ValueError(f"Unsupported or corrupted file '{file_path.name}': {exc}") from exc

        if fmt in JPEG_FORMATS:
            return "jpeg_image", fmt
        if fmt in SPATIAL_FORMATS:
            return "spatial_image", fmt

        raise ValueError(
            f"Unsupported image format '{fmt}'. Supported: PNG, BMP, WEBP, TIFF, JPEG, PDF."
        )

    def _format_response(
        self,
        file_path: Path,
        modality: str,
        fmt: str,
        labels: list[str],
        probs: np.ndarray,
        t0: float,
    ) -> dict[str, Any]:
        prob_map = {lbl: round(float(p), 6) for lbl, p in zip(labels, probs)}

        clean_key = next((lbl for lbl in labels if lbl.lower() in {"clean", "benign", "0"}), None)
        if clean_key is not None:
            stego_prob = float(1.0 - prob_map[clean_key])
        else:
            stego_prob = float(np.max(probs[1:])) if len(probs) > 1 else float(probs[0])

        is_stego = stego_prob >= self.stego_threshold
        if is_stego and clean_key is not None and len(labels) > 1:
            stego_candidates = {k: v for k, v in prob_map.items() if k != clean_key}
            predicted_class = max(stego_candidates, key=stego_candidates.get)
        elif not is_stego and clean_key is not None:
            predicted_class = clean_key
        else:
            predicted_class = labels[int(np.argmax(probs))]

        if stego_prob >= 0.80:
            risk_level = "HIGH"
        elif stego_prob >= self.stego_threshold:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return {
            "filename": file_path.name,
            "modality": modality,
            "format": fmt,
            "is_stego": bool(is_stego),
            "predicted_class": predicted_class,
            "predicted_algorithm": predicted_class,
            "stego_probability": round(stego_prob, 6),
            "confidence": round(float(prob_map[predicted_class]), 6),
            "risk_level": risk_level,
            "class_probabilities": prob_map,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def predict(self, file_path: str | Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        modality, fmt = self._detect_modality(path)

        if modality == "spatial_image":
            vec = extract_features(path).reshape(1, -1)
            probs = self.spatial_bundle["model"].predict_proba(vec)[0]
            return self._format_response(path, modality, fmt, self.spatial_bundle["labels"], probs, t0)

        if modality == "jpeg_image":
            vec = extract_features(path).reshape(1, -1)
            probs = self.jpeg_bundle["model"].predict_proba(vec)[0]
            return self._format_response(path, modality, fmt, self.jpeg_bundle["labels"], probs, t0)

        # PDF routing with exact named DataFrame columns
        pdf_b = self.pdf_bundle
        pdf_bytes = path.read_bytes()
        if self.pdf_feature_fn is not None:
            raw_feats = self.pdf_feature_fn(pdf_bytes)
        else:
            raw_feats = extract_pdf_features(pdf_bytes)

        if isinstance(raw_feats, dict):
            X_df = pd.DataFrame([raw_feats])[pdf_b["feature_names"]]
        else:
            X_df = pd.DataFrame(
                np.asarray(raw_feats, dtype=np.float32).reshape(1, -1),
                columns=pdf_b["feature_names"],
            )

        X_in: Any = pdf_b["scaler"].transform(X_df) if pdf_b["scaler"] is not None else X_df
        model = pdf_b["model"]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_in)[0]
        else:
            pred = int(model.predict(X_in)[0])
            probs = np.eye(len(pdf_b["labels"]), dtype=np.float32)[pred]

        return self._format_response(path, modality, fmt, pdf_b["labels"], probs, t0)

    def predict_bytes(self, data: bytes, filename: str = "upload.bin") -> dict[str, Any]:
        """Run inference directly on uploaded bytes (FastAPI UploadFile)."""
        suffix = Path(filename).suffix or ".bin"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(data)
            tmp_path = Path(tf.name)
        try:
            result = self.predict(tmp_path)
            result["filename"] = filename
            return result
        finally:
            if tmp_path.exists():
                os.remove(tmp_path)

    def predict_pil(
        self,
        pil_img: Image.Image,
        labels: list[str] | None = None,
        raw_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Compatibility wrapper for analyzer.py embedded PDF image scanning."""
        if raw_bytes is not None:
            return self.predict_bytes(raw_bytes, filename="embedded_image.bin")

        fmt = (pil_img.format or "PNG").upper()
        is_jpeg = fmt in JPEG_FORMATS
        buf = io.BytesIO()
        if is_jpeg:
            pil_img.convert("RGB").save(buf, format="JPEG", quality=95)
            fname = "embedded_image.jpg"
        else:
            pil_img.save(buf, format="PNG")
            fname = "embedded_image.png"
        return self.predict_bytes(buf.getvalue(), filename=fname)
