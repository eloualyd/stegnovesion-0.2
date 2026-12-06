import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from src.models.stego_cnn import ALGORITHM_LABELS, MultiClassStegoCNN

LABEL_ALIASES = {
    "clean": "clean",
    "cover": "clean",
    "lsb": "lsb_replacement",
    "lsb_replacement": "lsb_replacement",
    "lsb_replace": "lsb_replacement",
    "lsb_matching": "lsb_matching",
    "lsb_match": "lsb_matching",
    "pm1": "lsb_matching",
    "adaptive": "adaptive_spatial",
    "adaptive_spatial": "adaptive_spatial",
    "wow": "adaptive_spatial",
    "hill": "adaptive_spatial",
    "s_uniward": "adaptive_spatial",
    "uniward": "adaptive_spatial",
    "steghide": "jpeg_steghide",
    "jpeg_steghide": "jpeg_steghide",
    "dct": "jpeg_steghide",
}


def _detect_path_column(df: pd.DataFrame) -> str:
    for col in ("filepath", "image_path", "path", "file_path", "img_path", "filename", "file", "rel_path"):
        if col in df.columns:
            return col
    for col in df.columns:
        sample = str(df[col].iloc[0]).lower()
        if sample.endswith((".png", ".jpg", ".jpeg", ".bmp")):
            return col
    raise ValueError(f"Could not find image path column in CSV columns: {list(df.columns)}")


def _extract_canonical_labels(df: pd.DataFrame) -> pd.Series:
    # 1. Prefer any column whose string values map directly to ALGORITHM_LABELS
    for col in df.columns:
        if df[col].dtype == object:
            mapped = df[col].astype(str).str.strip().str.lower().map(LABEL_ALIASES)
            if mapped.notna().mean() >= 0.5:
                return mapped

    # 2. Fall back to integer class IDs (0..4) in standard label columns
    for col in ("label", "class", "target", "y", "class_id"):
        if col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            if numeric.notna().mean() >= 0.5:
                idx_map = {i: lbl for i, lbl in enumerate(ALGORITHM_LABELS)}
                return numeric.round().astype("Int64").map(idx_map)

    raise ValueError(
        f"Could not map CSV labels to {ALGORITHM_LABELS}.\n"
        f"Columns: {list(df.columns)}\nSample rows:\n{df.head(3)}"
    )


def _resolve_image_path(raw_path: str, csv_dir: Path) -> Path:
    p = Path(str(raw_path))
    if p.exists():
        return p
    alt = csv_dir / p
    if alt.exists():
        return alt
    return p


def _derive_groups(df: pd.DataFrame, path_col: str) -> pd.Series:
    for col in ("source_id", "cover_id", "base_id", "group_id", "cover_path", "source"):
        if col in df.columns:
            return df[col].astype(str)
    pattern = re.compile(r"_(clean|lsb_replacement|lsb_matching|adaptive_spatial|jpeg_steghide|stego)$")
    return df[path_col].apply(lambda x: pattern.sub("", Path(str(x)).stem))


class StegoCropDataset(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], crop_size: int = 256, train: bool = True):
        self.paths = paths
        self.labels = labels
        self.crop_size = crop_size
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        w, h = img.size

        if w < self.crop_size or h < self.crop_size:
            padded = Image.new("RGB", (max(w, self.crop_size), max(h, self.crop_size)))
            padded.paste(img, (0, 0))
            img = padded
            w, h = img.size

        if self.train:
            max_x = max(0, (w - self.crop_size) // 8)
            max_y = max(0, (h - self.crop_size) // 8)
            x0 = int(np.random.randint(0, max_x + 1)) * 8
            y0 = int(np.random.randint(0, max_y + 1)) * 8
        else:
            x0 = ((w - self.crop_size) // 2) & ~7
            y0 = ((h - self.crop_size) // 2) & ~7

        crop = img.crop((x0, y0, x0 + self.crop_size, y0 + self.crop_size))
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        if self.train and np.random.rand() < 0.5:
            arr = np.ascontiguousarray(arr[:, ::-1, :])

        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return tensor, self.labels[idx]


def train(csv_path: str, out_dir: str, epochs: int = 20, batch_size: int = 32, lr: float = 1e-3):
    csv_file = Path(csv_path)
    df = pd.read_csv(csv_file)
    path_col = _detect_path_column(df)
    df["canonical_label"] = _extract_canonical_labels(df)
    df = df[df["canonical_label"].isin(ALGORITHM_LABELS)].reset_index(drop=True)

    print("Loaded class distribution:\n" + df["canonical_label"].value_counts().to_string())

    label_to_idx = {lbl: i for i, lbl in enumerate(ALGORITHM_LABELS)}
    groups = _derive_groups(df, path_col)

    if groups.nunique() >= 5:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(splitter.split(df, df["canonical_label"], groups=groups))
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(splitter.split(df, df["canonical_label"]))

    all_paths = [_resolve_image_path(p, csv_file.parent) for p in df[path_col]]
    all_labels = [label_to_idx[lbl] for lbl in df["canonical_label"]]

    train_ds = StegoCropDataset([all_paths[i] for i in train_idx], [all_labels[i] for i in train_idx], crop_size=256, train=True)
    val_ds = StegoCropDataset([all_paths[i] for i in val_idx], [all_labels[i] for i in val_idx], crop_size=256, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiClassStegoCNN(num_classes=len(ALGORITHM_LABELS)).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        class_correct = [0] * len(ALGORITHM_LABELS)
        class_total = [0] * len(ALGORITHM_LABELS)
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += len(y)
                for p, t in zip(preds.cpu().tolist(), y.cpu().tolist()):
                    class_total[t] += 1
                    if p == t:
                        class_correct[t] += 1

        val_acc = correct / max(total, 1)
        per_cls = " | ".join(
            f"{lbl}:{class_correct[i]}/{class_total[i]}" for i, lbl in enumerate(ALGORITHM_LABELS)
        )
        print(f"Epoch {epoch:02d}/{epochs} | loss={total_loss/len(train_ds):.4f} | val_acc={val_acc:.4f} | {per_cls}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {"model_state_dict": model.state_dict(), "labels": ALGORITHM_LABELS, "val_acc": best_acc},
                out_path / "best_multiclass.pt",
            )

    print(f"Saved best model to {out_path / 'best_multiclass.pt'} (val_acc={best_acc:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/multiclass/metadata_multiclass.csv")
    parser.add_argument("--out-dir", default="outputs/multiclass_cnn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args.csv, args.out_dir, args.epochs, args.batch_size, args.lr)
