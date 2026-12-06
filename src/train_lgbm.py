import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.srm_extractor import FEATURE_VERSION, extract_features
from src.models.hybrid_stego import HybridStegoEnsemble


def _extract_one(path_str: str) -> np.ndarray:
    return extract_features(path_str)


def load_or_extract(df: pd.DataFrame, cache_file: Path, workers: int) -> np.ndarray:
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=True)
        cached_ver = str(data["version"]) if "version" in data else ""
        if len(data["X"]) == len(df) and cached_ver == FEATURE_VERSION:
            print(f"Loaded cached features from {cache_file} ({data['X'].shape})")
            return data["X"]

    paths = df["filepath"].tolist()
    print(f"Extracting {FEATURE_VERSION} features for {len(paths)} images using {workers} CPU workers...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        feats = list(ex.map(_extract_one, paths, chunksize=8))

    X = np.vstack(feats).astype(np.float32)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, X=X, version=FEATURE_VERSION)
    return X


def train_domain(csv_path: str, model_out: str, cache_name: str, workers: int):
    df = pd.read_csv(csv_path).reset_index(drop=True)
    labels = sorted(df["label"].unique().tolist())
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y = df["label"].map(label_to_idx).to_numpy(dtype=np.int32)

    X = load_or_extract(df, Path("outputs/cache") / f"{cache_name}.npz", workers)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter.split(X, y, groups=df["source_id"]))

    is_binary = len(labels) == 2

    linear_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.15 if not is_binary else 0.5,
            max_iter=1500,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    linear_pipe.fit(X[train_idx], y[train_idx])

    lgbm_model = lgb.LGBMClassifier(
        objective="binary" if is_binary else "multiclass",
        num_class=1 if is_binary else len(labels),
        n_estimators=1500,
        learning_rate=0.025,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_samples=25,
        reg_alpha=1.0,
        reg_lambda=2.0,
        class_weight="balanced",
        n_jobs=workers,
        random_state=42,
        verbose=-1,
    )

    lgbm_model.fit(
        X[train_idx],
        y[train_idx],
        eval_X=X[val_idx],
        eval_y=y[val_idx],
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )

    ensemble = HybridStegoEnsemble(
        linear_pipe=linear_pipe,
        lgbm_model=lgbm_model,
        lgbm_weight=0.75 if is_binary else 0.45,
    )

    probs = ensemble.predict_proba(X[val_idx])
    preds = np.argmax(probs, axis=1)
    macro_f1 = f1_score(y[val_idx], preds, average="macro")

    print(f"\n=== {cache_name.upper()} Validation Results (macro F1 = {macro_f1:.4f}) ===")
    print(classification_report(y[val_idx], preds, target_names=labels, digits=4))

    if not is_binary and "clean" in label_to_idx:
        clean_idx = label_to_idx["clean"]
        y_bin = (y[val_idx] != clean_idx).astype(np.int32)
        p_stego = 1.0 - probs[:, clean_idx]
        bin_preds = (p_stego >= 0.5).astype(np.int32)
        bin_f1 = f1_score(y_bin, bin_preds)
        bin_auc = roc_auc_score(y_bin, p_stego)
        print(f"Binary Clean-vs-Stego -> F1: {bin_f1:.4f} | ROC-AUC: {bin_auc:.4f}")

    out_path = Path(model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": ensemble, "labels": labels, "feature_dim": X.shape[1]}, out_path)
    print(f"Saved model bundle to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache-name", required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    train_domain(args.csv, args.out, args.cache_name, args.workers)
