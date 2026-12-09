"""Converts every TIFF under a folder to an 8-bit PNG (gray or RGB).

Usage: python3 tiff_to_png.py SOURCE_DIR DEST_DIR
Output names are <volume>_<file>.png, e.g. misc_4.2.03.png.
"""

import pathlib
import sys

from PIL import Image


def to_8bit(image):
    """Returns `image` as mode L or RGB."""
    if image.mode in ("L", "RGB"):
        return image
    if image.mode.startswith("I"):  # 16- or 32-bit integer gray.
        return image.convert("I").point(lambda v: v * (1 / 256)).convert("L")
    if image.mode in ("1", "LA"):
        return image.convert("L")
    return image.convert("RGB")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source = pathlib.Path(sys.argv[1])
    dest = pathlib.Path(sys.argv[2])
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() not in (".tif", ".tiff"):
            continue
        name = f"{path.parent.name}_{path.stem}.png"
        with Image.open(path) as image:
            to_8bit(image).save(dest / name)
        count += 1
    print(f"Converted {count} TIFF files into {dest}")


if __name__ == "__main__":
    main()
