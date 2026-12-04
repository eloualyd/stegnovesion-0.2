from pathlib import Path
from PIL import Image
import numpy as np
import torch

from src.models.cnn import SmallStegoCNN
from src.utils.reproducibility import get_device


class StegoPredictor:
    """Production inference wrapper for trained SmallStegoCNN checkpoints."""

    def __init__(self, checkpoint_path: str | Path = "outputs/image_cnn_baseline/best_model.pt", device: str = "auto"):
        self.device = get_device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]

        self.channels = int(self.cfg["data"]["image_channels"])
        self.patch_size = self.cfg["data"].get("patch_size")
        self.threshold = float(self.cfg["evaluation"]["threshold"])
        self.aggregation = self.cfg["evaluation"].get("aggregation", "mean")

        self.model = SmallStegoCNN(
            in_channels=self.channels,
            dropout=float(self.cfg["model"]["dropout"]),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def _extract_tensors(self, image: Image.Image) -> torch.Tensor:
        mode = "L" if self.channels == 1 else "RGB"
        image = image.convert(mode)
        width, height = image.size

        crops = []
        if self.patch_size is not None and width >= self.patch_size and height >= self.patch_size:
            ps = int(self.patch_size)
            for r in range(height // ps):
                for c in range(width // ps):
                    crops.append(image.crop((c * ps, r * ps, (c + 1) * ps, (r + 1) * ps)))
        else:
            # AdaptiveAvgPool2d allows whole-image inference if image < patch_size or patch_size is None
            crops.append(image)

        tensors = []
        for crop in crops:
            arr = np.asarray(crop, dtype=np.float32) / 255.0
            arr = arr[None, :, :] if arr.ndim == 2 else arr.transpose(2, 0, 1)
            tensors.append(torch.from_numpy(arr.copy()))
        return torch.stack(tensors, dim=0)

    @torch.no_grad()
    def predict_image(self, image: str | Path | Image.Image, agg: str | None = None) -> dict:
        if not isinstance(image, Image.Image):
            with Image.open(image) as img:
                img.load()
                batch = self._extract_tensors(img).to(self.device)
        else:
            batch = self._extract_tensors(image).to(self.device)

        patch_probs = torch.softmax(self.model(batch), dim=1)[:, 1].cpu().tolist()
        method = agg or self.aggregation
        stego_prob = max(patch_probs) if method == "max" else sum(patch_probs) / len(patch_probs)
        is_stego = stego_prob >= self.threshold

        return {
            "prediction": "stego" if is_stego else "cover",
            "is_stego": bool(is_stego),
            "stego_probability": round(float(stego_prob), 6),
            "threshold": self.threshold,
            "aggregation": method,
            "patches_analyzed": len(patch_probs),
        }
