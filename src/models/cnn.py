import numpy as np
import torch
from torch import nn


def _rotate_or_flip(kernel_5x5: np.ndarray, k_rot90: int) -> np.ndarray:
    return np.rot90(kernel_5x5, k=k_rot90)


def build_srm_30_kernels() -> torch.Tensor:
    """Return the canonical 30-kernel 5x5 Spatial Rich Model (SRM) high-pass filter bank."""
    kernels = []
    scales = []

    # --- 1. 1st-order directional derivatives (8 kernels, scale = 1) ---
    # Orthogonal base (East: [-1, 1]) -> 4 rotations (E, N, W, S)
    d1_ortho = np.zeros((5, 5), dtype=np.float32)
    d1_ortho[2, 2] = -1.0
    d1_ortho[2, 3] = 1.0
    # Diagonal base (North-East) -> 4 rotations (NE, NW, SW, SE)
    d1_diag = np.zeros((5, 5), dtype=np.float32)
    d1_diag[2, 2] = -1.0
    d1_diag[1, 3] = 1.0

    for rot in range(4):
        kernels.append(_rotate_or_flip(d1_ortho, rot))
        scales.append(1.0)
        kernels.append(_rotate_or_flip(d1_diag, rot))
        scales.append(1.0)

    # --- 2. 2nd-order directional derivatives (8 kernels, scale = 2) ---
    # Horizontal & Vertical (2 unique orientations; symmetric, so include each twice or all 4 rotations)
    d2_ortho = np.zeros((5, 5), dtype=np.float32)
    d2_ortho[2, 1:4] = [1.0, -2.0, 1.0]
    d2_diag = np.zeros((5, 5), dtype=np.float32)
    d2_diag[1, 3] = 1.0
    d2_diag[2, 2] = -2.0
    d2_diag[3, 1] = 1.0

    for rot in range(4):
        kernels.append(_rotate_or_flip(d2_ortho, rot))
        scales.append(2.0)
        kernels.append(_rotate_or_flip(d2_diag, rot))
        scales.append(2.0)

    # --- 3. 3rd-order directional derivatives (8 kernels, scale = 3) ---
    # Asymmetric [-1, 3, -3, 1] across all 4 orthogonal and 4 diagonal directions
    d3_ortho = np.zeros((5, 5), dtype=np.float32)
    d3_ortho[2, 1:5] = [-1.0, 3.0, -3.0, 1.0]
    d3_diag = np.zeros((5, 5), dtype=np.float32)
    d3_diag[3, 1] = -1.0
    d3_diag[2, 2] = 3.0
    d3_diag[1, 3] = -3.0
    d3_diag[0, 4] = 1.0

    for rot in range(4):
        kernels.append(_rotate_or_flip(d3_ortho, rot))
        scales.append(3.0)
        kernels.append(_rotate_or_flip(d3_diag, rot))
        scales.append(3.0)

    # --- 4. 3x3 Edge filters (4 directional kernels, scale = 4) ---
    edge_3x3 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    for rot in range(4):
        kernels.append(_rotate_or_flip(edge_3x3, rot))
        scales.append(4.0)

    # --- 5. 3x3 Square & 5x5 Square filters (2 kernels, scales = 4 and 12) ---
    square_3x3 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    square_5x5 = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    )
    kernels.extend([square_3x3, square_5x5])
    scales.extend([4.0, 12.0])

    kernel_tensor = torch.from_numpy(np.stack(kernels, axis=0))  # (30, 5, 5)
    scale_tensor = torch.tensor(scales, dtype=torch.float32).view(-1, 1, 1)
    return (kernel_tensor / scale_tensor).unsqueeze(1)  # (30, 1, 5, 5)


class SRMConv2d(nn.Module):
    """Fixed 30-kernel Spatial Rich Model (SRM) residual extraction layer."""

    def __init__(self, in_channels: int = 1, clamp_threshold: float = 3.0 / 255.0):
        super().__init__()
        base_kernels = build_srm_30_kernels()  # (30, 1, 5, 5)
        num_kernels = base_kernels.shape[0]
        self.out_channels = num_kernels * in_channels

        weight = base_kernels.repeat(in_channels, 1, 1, 1)  # (30 * in_channels, 1, 5, 5)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=self.out_channels,
            kernel_size=5,
            padding=2,
            groups=in_channels,
            bias=False,
        )
        self.conv.weight.data.copy_(weight)
        for param in self.conv.parameters():
            param.requires_grad = False

        self.trunc = nn.Hardtanh(min_val=-clamp_threshold, max_val=clamp_threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunc(self.conv(x))


class SmallStegoCNN(nn.Module):
    """Steganalysis CNN with fixed 30-kernel SRM residual preprocessing."""

    def __init__(self, in_channels: int = 1, dropout: float = 0.30):
        super().__init__()
        self.srm = SRMConv2d(in_channels=in_channels)
        srm_channels = self.srm.out_channels  # 30 for grayscale, 90 for RGB

        self.features = nn.Sequential(
            nn.Conv2d(srm_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residuals = self.srm(x)
        return self.classifier(self.features(residuals))
