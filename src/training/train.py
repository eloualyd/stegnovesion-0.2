import argparse
import json
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.config import load_config, experiment_dir
from src.utils.reproducibility import set_seed, get_device
from src.data.dataset import ImageStegoDataset
from src.models.cnn import SmallStegoCNN


def aggregate_image_predictions(
    sample_paths: list[str],
    labels: list[int],
    probs: list[float],
    method: str = "mean",
) -> tuple[list[int], list[float]]:
    """Aggregate patch-level stego probabilities into one probability per source image."""
    df = pd.DataFrame({
        "path": sample_paths,
        "label": labels,
        "prob": probs,
    })
    agg_fn = "max" if method == "max" else "mean"
    grouped = df.groupby("path", sort=False).agg(
        label=("label", "first"),
        prob=("prob", agg_fn),
    )
    return grouped["label"].astype(int).tolist(), grouped["prob"].astype(float).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["experiment"]["seed"]))
    device = get_device(cfg["training"]["device"])
    out_dir = experiment_dir(cfg)

    all_rows = pd.read_csv(cfg["data"]["splits_csv"])
    train_rows = all_rows[all_rows.split == "train"]
    val_rows = all_rows[all_rows.split == "val"]
    channels = int(cfg["data"]["image_channels"])
    size = cfg["data"]["image_size"]
    patch_size = cfg["data"].get("patch_size")
    agg_method = cfg["evaluation"].get("aggregation", "mean")

    train_ds = ImageStegoDataset(cfg["data"]["root"], train_rows, channels, size, patch_size)
    val_ds = ImageStegoDataset(cfg["data"]["root"], val_rows, channels, size, patch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    model = SmallStegoCNN(
        in_channels=channels,
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)

    if cfg["training"].get("use_class_weights", True):
        counts = train_rows["label"].value_counts().sort_index()
        weights = (len(train_rows) / (2.0 * counts)).values
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        train_criterion = nn.CrossEntropyLoss(weight=class_weights)
        val_criterion = nn.NLLLoss(weight=class_weights)
    else:
        train_criterion = nn.CrossEntropyLoss()
        val_criterion = nn.NLLLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    best_val_loss = float("inf")
    patience = int(cfg["training"]["early_stopping_patience"])
    wait = 0
    history = []
    best_path = out_dir / "best_model.pt"
    val_sample_paths = [str(s[0]) for s in val_ds.samples]
    threshold = float(cfg["evaluation"]["threshold"])

    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = train_criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_patch_probs, val_patch_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                probs = torch.softmax(model(x), dim=1)[:, 1].cpu().tolist()
                val_patch_probs.extend(probs)
                val_patch_labels.extend(y.tolist())

        img_labels, img_probs = aggregate_image_predictions(
            val_sample_paths, val_patch_labels, val_patch_probs, method=agg_method
        )

        # Compute whole-image cross-entropy loss from aggregated probabilities
        p1 = torch.tensor(img_probs, dtype=torch.float32, device=device).clamp(1e-7, 1.0 - 1e-7)
        log_probs = torch.stack([torch.log(1.0 - p1), torch.log(p1)], dim=1)
        target = torch.tensor(img_labels, dtype=torch.long, device=device)
        val_loss = val_criterion(log_probs, target).item()

        img_preds = [1 if p >= threshold else 0 for p in img_probs]
        val_acc = sum(int(pred == lbl) for pred, lbl in zip(img_preds, img_labels)) / max(len(img_labels), 1)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_images": len(img_labels),
        }
        print(record)
        history.append(record)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            wait = 0
            torch.save({"model_state": model.state_dict(), "config": cfg}, best_path)
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping.")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
