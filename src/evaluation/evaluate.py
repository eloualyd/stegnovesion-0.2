import argparse
import json
import time
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.utils.config import load_config, experiment_dir
from src.utils.reproducibility import get_device
from src.data.dataset import ImageStegoDataset
from src.models.cnn import SmallStegoCNN
from src.evaluation.metrics import calculate_metrics


def aggregate_patch_predictions(
    sample_paths: list[str],
    labels: list[int],
    probs: list[float],
    method: str = "mean",
) -> tuple[list[int], list[float], list[str]]:
    """Group patch-level predictions by source image path into whole-image predictions."""
    df = pd.DataFrame({
        "path": sample_paths,
        "label": labels,
        "prob": probs,
    })
    agg_fn = "max" if method == "max" else "mean"
    grouped = df.groupby("path", sort=False).agg(
        label=("label", "first"),
        prob=("prob", agg_fn),
    ).reset_index()

    return (
        grouped["label"].astype(int).tolist(),
        grouped["prob"].astype(float).tolist(),
        grouped["path"].tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--agg",
        default="mean",
        choices=["mean", "max"],
        help="How to aggregate patch probabilities per image when patch_size is set.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["training"]["device"])
    out_dir = experiment_dir(cfg)

    checkpoint = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    model = SmallStegoCNN(
        in_channels=int(cfg["data"]["image_channels"]),
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    rows = pd.read_csv(cfg["data"]["splits_csv"])
    rows = rows[rows.split == args.split]
    patch_size = cfg["data"].get("patch_size")
    ds = ImageStegoDataset(
        cfg["data"]["root"],
        rows,
        cfg["data"]["image_channels"],
        cfg["data"]["image_size"],
        patch_size,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    patch_labels, patch_probs = [], []
    start = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            p = torch.softmax(model(x), dim=1)[:, 1].cpu().tolist()
            patch_probs.extend(p)
            patch_labels.extend(y.tolist())
    elapsed = time.perf_counter() - start

    threshold = float(cfg["evaluation"]["threshold"])
    sample_paths = [str(s[0]) for s in ds.samples]
    img_labels, img_probs, _ = aggregate_patch_predictions(
        sample_paths, patch_labels, patch_probs, method=args.agg
    )

    metrics = calculate_metrics(img_labels, img_probs, threshold=threshold)
    metrics["split"] = args.split
    metrics["aggregation"] = args.agg if patch_size is not None else "none"
    metrics["images"] = len(img_labels)
    metrics["patches"] = len(ds)
    metrics["total_inference_seconds"] = elapsed
    metrics["mean_inference_ms_per_image"] = (elapsed / max(len(img_labels), 1)) * 1000.0

    if patch_size is not None:
        metrics["patch_level_metrics"] = calculate_metrics(
            patch_labels, patch_probs, threshold=threshold
        )

    output_path = out_dir / f"metrics_{args.split}.json"
    output_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
