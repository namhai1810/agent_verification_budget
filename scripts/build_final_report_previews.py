#!/usr/bin/env python3
"""Build lightweight JPEG previews for images embedded in the main report."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "src" / "final_report_241026.md"
DEFAULT_OUTPUT = ROOT / "results" / "final_report_241026" / "previews"
IMAGE_PATTERN = re.compile(r"!\[([^]]*)\]\(([^)]+)\)")


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return cleaned[:64] or "figure"


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(background, rgba).convert("RGB")


def build_previews(
    report: Path,
    output: Path,
    *,
    max_width: int,
    max_height: int,
    quality: int,
) -> dict[str, object]:
    text = report.read_text(encoding="utf-8")
    matches = list(IMAGE_PATTERN.finditer(text))
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    replacements: dict[str, str] = {}

    for index, match in enumerate(matches, start=1):
        alt, reference = match.groups()
        source = (report.parent / reference).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Missing report image: {source}")

        digest = hashlib.sha256(reference.encode("utf-8")).hexdigest()[:10]
        target = output / f"{index:02d}_{_slug(source.stem)}_{digest}.jpg"
        with Image.open(source) as image:
            original_size = image.size
            preview = _flatten_to_rgb(image)
            preview.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            preview.save(
                target,
                format="JPEG",
                quality=quality,
                optimize=True,
                progressive=True,
            )
            preview_size = preview.size

        relative = Path("..") / "results" / "final_report_241026" / "previews" / target.name
        replacement = f"![{alt}]({relative.as_posix()})"
        replacements[match.group(0)] = replacement
        records.append(
            {
                "alt": alt,
                "source": reference,
                "preview": relative.as_posix(),
                "original_width": original_size[0],
                "original_height": original_size[1],
                "preview_width": preview_size[0],
                "preview_height": preview_size[1],
                "preview_bytes": target.stat().st_size,
            }
        )

    updated = text
    for original, replacement in replacements.items():
        updated = updated.replace(original, replacement)
    report.write_text(updated, encoding="utf-8")

    manifest = {
        "report": str(report.relative_to(ROOT)),
        "max_width": max_width,
        "max_height": max_height,
        "quality": quality,
        "image_count": len(records),
        "total_preview_bytes": sum(int(record["preview_bytes"]) for record in records),
        "images": records,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-width", type=int, default=1400)
    parser.add_argument("--max-height", type=int, default=900)
    parser.add_argument("--quality", type=int, default=72)
    args = parser.parse_args()
    manifest = build_previews(
        args.report.resolve(),
        args.output.resolve(),
        max_width=args.max_width,
        max_height=args.max_height,
        quality=args.quality,
    )
    size_mib = manifest["total_preview_bytes"] / (1024 * 1024)
    print(f"Created {manifest['image_count']} previews ({size_mib:.2f} MiB total)")


if __name__ == "__main__":
    main()
