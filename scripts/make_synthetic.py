"""Writes N synthetic RGB test images (binary PPM) without extra packages.

Usage: python3 make_synthetic.py DEST_DIR [COUNT]
Each image mixes gradients, circles, stripes and noise, so every filter
(blur, edges, equalization) has visible structure to work on.
"""

import math
import pathlib
import random
import sys


def make_image(index, width, height):
    rng = random.Random(index)
    circles = [(rng.uniform(0, width), rng.uniform(0, height),
                rng.uniform(20, min(width, height) / 3),
                [rng.randrange(256) for _ in range(3)]) for _ in range(6)]
    stripe = rng.uniform(8, 40)
    data = bytearray()
    for y in range(height):
        for x in range(width):
            r = 255 * x // width
            g = 255 * y // height
            b = 128 + int(100 * math.sin(x / stripe))
            for cx, cy, radius, color in circles:
                if (x - cx) ** 2 + (y - cy) ** 2 < radius * radius:
                    r, g, b = color
            noise = rng.randint(-12, 12)
            data += bytes(max(0, min(255, v + noise)) for v in (r, g, b))
    return data


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    dest = pathlib.Path(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        width, height = (512, 512) if i % 10 else (1024, 768)
        header = f"P6 {width} {height} 255\n".encode()
        path = dest / f"synthetic_{i:03d}.ppm"
        path.write_bytes(header + make_image(i, width, height))
    print(f"Wrote {count} synthetic images to {dest}")


if __name__ == "__main__":
    main()
