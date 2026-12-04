#!/usr/bin/env python3
"""Scan datasets/image/cover and datasets/image/stego and generate datasets/metadata.csv
with matching group_ids for paired cover/stego images.
"""

import argparse
import csv
import re
from pathlib import Path
from PIL import Image

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def canonical_group_id(stem: str) -> str:
    """Normalize a filename stem so cover and stego variants produce the same group_id."""
    s = stem.lower()
    s = re.sub(r"(^stego[_-]?|[_-]?stego$)", "", s)
    s = re.sub(r"[-\s]+", "_", s)
    s = re.sub(r"([a-z])(\d)", r"\1_\2", s)
    return s.strip("_")


def collect_images(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    mapping: dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS:
            gid = canonical_group_id(p.stem)
            if gid in mapping:
                raise ValueError(
                    f"Duplicate group_id \"{gid}\" in {folder}: {mapping[gid].name} and {p.name}"
                )
            mapping[gid] = p
    return mapping


def main():
    parser = argparse.ArgumentParser(description="Generate datasets/metadata.csv from cover/stego folders.")
    parser.add_argument("--root", type=Path, default=Path("datasets/image"), help="Dataset image root")
    parser.add_argument("--output", type=Path, default=Path("datasets/metadata.csv"), help="Output metadata CSV")
    parser.add_argument("--source-dataset", type=str, default="custom", help="Source dataset label")
    parser.add_argument("--embedding-method", type=str, default="documented_method", help="Embedding method name")
    parser.add_argument("--payload-rate", type=str, default="", help="Payload rate (e.g., 0.2 or 0.4)")
    parser.add_argument("--strict-pairs", action="store_true", help="Fail if any image lacks a pair")
    args = parser.parse_args()

    covers = collect_images(args.root / "cover")
    stegos = collect_images(args.root / "stego")

    all_ids = sorted(set(covers.keys()) | set(stegos.keys()))
    missing_stego = sorted(set(covers.keys()) - set(stegos.keys()))
    missing_cover = sorted(set(stegos.keys()) - set(covers.keys()))

    if missing_stego or missing_cover:
        msg = []
        if missing_stego:
            msg.append(f"Missing stego for group_ids: {missing_stego[:10]}")
        if missing_cover:
            msg.append(f"Missing cover for group_ids: {missing_cover[:10]}")
        summary = " | ".join(msg)
        if args.strict_pairs:
            raise ValueError(f"Unpaired images detected! {summary}")
        print(f"WARNING: {summary}")

    rows = []
    for gid in all_ids:
        if gid in covers:
            c_path = covers[gid]
            with Image.open(c_path) as img:
                w, h = img.size
                fmt = img.format or c_path.suffix.lstrip(".").upper()
            rows.append({
                "path": c_path.relative_to(args.root).as_posix(),
                "label": 0,
                "group_id": gid,
                "source_dataset": args.source_dataset,
                "embedding_method": "",
                "payload_rate": "",
                "image_format": fmt,
                "width": w,
                "height": h,
                "split": "",
            })

        if gid in stegos:
            s_path = stegos[gid]
            with Image.open(s_path) as img:
                w, h = img.size
                fmt = img.format or s_path.suffix.lstrip(".").upper()
            rows.append({
                "path": s_path.relative_to(args.root).as_posix(),
                "label": 1,
                "group_id": gid,
                "source_dataset": args.source_dataset,
                "embedding_method": args.embedding_method,
                "payload_rate": args.payload_rate,
                "image_format": fmt,
                "width": w,
                "height": h,
                "split": "",
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path",
        "label",
        "group_id",
        "source_dataset",
        "embedding_method",
        "payload_rate",
        "image_format",
        "width",
        "height",
        "split",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    paired_count = len(set(covers.keys()) & set(stegos.keys()))
    print(f"Wrote {len(rows)} rows ({paired_count} matched cover/stego pairs) to {args.output}")


if __name__ == "__main__":
    main()
