import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ALGORITHM_LABELS = [
    "clean",
    "lsb_replacement",
    "lsb_matching",
    "adaptive_spatial",
    "jpeg_steghide",
]


def _build_srm_kernels() -> torch.Tensor:
    """Builds a 30-kernel 5x5 Spatial Rich Model (SRM) high-pass residual bank."""
    k1 = np.array([[0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, -1, 1, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]], dtype=np.float32)

    k2 = np.array([[0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0],
                   [0, 1, -2, 1, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]], dtype=np.float32)

    k3 = np.array([[0, 0, 0, 0, 0],
                   [0, -1, 2, -1, 0],
                   [0, 2, -4, 2, 0],
                   [0, -1, 2, -1, 0],
                   [0, 0, 0, 0, 0]], dtype=np.float32) / 4.0

    k4 = np.array([[-1, 2, -2, 2, -1],
                   [2, -6, 8, -6, 2],
                   [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2],
                   [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0

    k5 = np.array([[0, 0, 0, 0, 0],
                   [0, -1, 2, -1, 0],
                   [0, 2, -4, 2, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]], dtype=np.float32) / 4.0

    base = [k1, k2, k3, k4, k5]
    kernels = []
    for k in base:
        for rot in range(4):
            kernels.append(np.rot90(k, rot))
            if len(kernels) == 30:
                break
        if len(kernels) == 30:
            break

    idx = 0
    while len(kernels) < 30:
        kernels.append(np.fliplr(kernels[idx]))
        idx += 1

    arr = np.stack(kernels[:30], axis=0)[:, None, :, :]
    arr = np.repeat(arr, 3, axis=1) / 3.0
    return torch.from_numpy(arr.astype(np.float32))


class TLU(nn.Module):
    """Truncated Linear Unit to clamp image edges and isolate stego noise."""
    def __init__(self, threshold: float = 3.0):
        super().__init__()
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, -self.threshold, self.threshold)


class MultiClassStegoCNN(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.srm = nn.Conv2d(3, 30, kernel_size=5, padding=2, bias=False)
        with torch.no_grad():
            self.srm.weight.copy_(_build_srm_kernels())
        self.srm.weight.requires_grad = False

        self.tlu = TLU(threshold=3.0)

        self.features = nn.Sequential(
            nn.Conv2d(30, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),

            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tlu(self.srm(x))
        x = self.features(x)
        return self.classifier(x)

    @torch.no_grad()
    def predict_pil(
        self,
        pil_img: Image.Image,
        labels: list[str] | None = None,
        crop_size: int = 256,
    ) -> dict:
        """Native-resolution 5-crop inference aligned to 8x8 JPEG DCT blocks."""
        labels = labels or ALGORITHM_LABELS
        device = next(self.parameters()).device
        img = pil_img.convert("RGB")
        w, h = img.size

        if w < crop_size or h < crop_size:
            padded = Image.new("RGB", (max(w, crop_size), max(h, crop_size)))
            padded.paste(img, (0, 0))
            img = padded
            w, h = img.size

        cx = ((w - crop_size) // 2) & ~7
        cy = ((h - crop_size) // 2) & ~7
        rx = (w - crop_size) & ~7
        by = (h - crop_size) & ~7

        boxes = [
            (cx, cy, cx + crop_size, cy + crop_size),
            (0, 0, crop_size, crop_size),
            (rx, 0, rx + crop_size, crop_size),
            (0, by, crop_size, by + crop_size),
            (rx, by, rx + crop_size, by + crop_size),
        ]

        tensors = []
        for box in boxes:
            arr = np.asarray(img.crop(box), dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

        batch = torch.stack(tensors).to(device)
        self.eval()
        probs = F.softmax(self(batch), dim=1).mean(dim=0).cpu().numpy()

        class_probs = {lbl: round(float(probs[i]), 4) for i, lbl in enumerate(labels)}
        clean_idx = labels.index("clean") if "clean" in labels else 0
        stego_prob = float(1.0 - probs[clean_idx])

        best_idx = int(np.argmax(probs))
        predicted_algo = labels[best_idx]
        if stego_prob >= 0.50 and best_idx == clean_idx:
            non_clean_probs = probs.copy()
            non_clean_probs[clean_idx] = -1.0
            predicted_algo = labels[int(np.argmax(non_clean_probs))]

        return {
            "is_stego": stego_prob >= 0.50,
            "predicted_algorithm": predicted_algo,
            "stego_probability": round(stego_prob, 4),
            "class_probabilities": class_probs,
        }


def load_stego_model(ckpt_path: str, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    labels = ckpt.get("labels", ALGORITHM_LABELS) if isinstance(ckpt, dict) else ALGORITHM_LABELS
    model = MultiClassStegoCNN(num_classes=len(labels))
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model, labels
