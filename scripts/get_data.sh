#!/usr/bin/env bash
# Downloads three volumes of the USC-SIPI image database (misc, textures,
# aerials: about 140 images, up to 2250 x 2250 pixels) and converts the
# TIFF files to PNG in data/images.
#
# If the download fails (for example, no internet in the lab), it falls
# back to generating synthetic test images so the pipeline can still run.
set -euo pipefail

cd "$(dirname "$0")/.."
RAW_DIR=data/raw
OUT_DIR=data/images
VOLUMES="misc textures aerials"
BASE_URL=https://sipi.usc.edu/database

mkdir -p "$RAW_DIR" "$OUT_DIR"

download_ok=1
for volume in $VOLUMES; do
  archive="$RAW_DIR/$volume.tar.gz"
  if [ ! -s "$archive" ]; then
    echo "Downloading $BASE_URL/$volume.tar.gz"
    if ! curl -fL --retry 2 -o "$archive" "$BASE_URL/$volume.tar.gz"; then
      echo "Download of $volume failed." >&2
      rm -f "$archive"
      download_ok=0
      continue
    fi
  fi
  tar -xzf "$archive" -C "$RAW_DIR"
done

if [ "$download_ok" -eq 1 ]; then
  python3 -c "import PIL" 2>/dev/null || python3 -m pip install --user pillow
  python3 scripts/tiff_to_png.py "$RAW_DIR" "$OUT_DIR"
else
  echo "Falling back to synthetic images." >&2
  python3 scripts/make_synthetic.py "$OUT_DIR" 200
fi

echo "$(ls "$OUT_DIR" | wc -l) images in $OUT_DIR"
