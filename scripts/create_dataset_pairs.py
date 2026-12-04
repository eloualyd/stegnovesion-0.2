import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

SUPPORTED_EXTS = {".pgm", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def embed_lsb_matching(arr: np.ndarray, bpp: float, rng: np.random.Generator) -> np.ndarray:
    """Embed a random binary payload at `bpp` bits per pixel using +/-1 LSB matching."""
    stego = arr.copy()
    flat = stego.reshape(-1)
    total_pixels = flat.size
    num_bits = int(round(total_pixels * bpp))
    if num_bits <= 0:
        return stego

    num_bits = min(num_bits, total_pixels)
    target_indices = rng.choice(total_pixels, size=num_bits, replace=False)
    payload_bits = rng.integers(0, 2, size=num_bits, dtype=np.uint8)

    current_lsbs = flat[target_indices] & 1
    mismatch_mask = current_lsbs != payload_bits
    mismatch_indices = target_indices[mismatch_mask]

    # Random +/-1 step with boundary clamping at 0 and 255
    steps = rng.choice(np.array([-1, 1], dtype=np.int16), size=mismatch_indices.size)
    vals = flat[mismatch_indices].astype(np.int16)
    steps = np.where(vals == 0, 1, steps)
    steps = np.where(vals == 255, -1, steps)

    flat[mismatch_indices] = (vals + steps).astype(np.uint8)
    return stego


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw cover images to lossless PNG and generate matched LSB-matching stego pairs."
    )
    parser.add_argument("--source-dir", required=True, help="Directory containing raw cover images (PGM/PNG/TIFF/BMP)")
    parser.add_argument("--cover-out", default="datasets/image/cover", help="Output directory for clean PNG covers")
    parser.add_argument("--stego-out", default="datasets/image/stego", help="Output directory for stego PNGs")
    parser.add_argument("--bpp", type=float, default=0.40, help="Payload rate in bits per pixel (e.g., 0.1 to 0.5)")
    parser.add_argument("--channels", type=int, default=1, choices=[1, 3], help="1 for grayscale (L), 3 for RGB")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on number of pairs to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible embedding")
    args = parser.parse_args()

    if not (0.0 < args.bpp <= 1.0):
        raise ValueError(f"--bpp must be in (0.0, 1.0], got {args.bpp}")

    src_dir = Path(args.source_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    cover_dir = Path(args.cover_out)
    stego_dir = Path(args.stego_out)
    cover_dir.mkdir(parents=True, exist_ok=True)
    stego_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in src_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if args.max_images is not None:
        files = files[: args.max_images]

    if not files:
        raise RuntimeError(f"No supported images found in {src_dir}")

    rng = np.random.default_rng(args.seed)
    mode = "L" if args.channels == 1 else "RGB"
    created = 0

    for idx, src_path in enumerate(tqdm(files, desc=f"Generating pairs ({args.bpp} bpp)")):
        stem = f"img_{idx:06d}"
        cover_path = cover_dir / f"{stem}.png"
        stego_path = stego_dir / f"{stem}_stego.png"

        with Image.open(src_path) as img:
            converted = img.convert(mode)
            cover_arr = np.asarray(converted, dtype=np.uint8)

        stego_arr = embed_lsb_matching(cover_arr, bpp=args.bpp, rng=rng)

        Image.fromarray(cover_arr, mode=mode).save(cover_path, format="PNG", compress_level=1)
        Image.fromarray(stego_arr, mode=mode).save(stego_path, format="PNG", compress_level=1)
        created += 1

    print(f"Done: created {created} lossless PNG pairs in {cover_dir} and {stego_dir} at {args.bpp} bpp.")


if __name__ == "__main__":
    main()
