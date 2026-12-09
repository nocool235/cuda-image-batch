# CUDA Batch Image Filter

`imgbatch` is a command-line program that runs a folder of images through
custom CUDA kernels. It is built for throughput on many inputs. By default
it processes about 140 images from the USC-SIPI image database, ranging from
256 × 256 to 2250 × 2250 pixels.

Five filters are available, each made from hand-written kernels (no NPP or
OpenCV):

| Filter      | GPU work                                                                 |
|-------------|--------------------------------------------------------------------------|
| `grayscale` | RGB → luma (BT.601), one thread per pixel                                 |
| `blur`      | Separable Gaussian blur: row pass → float buffer → column pass, weights in `__constant__` memory, works on gray or RGB |
| `sobel`     | Grayscale, then 3 × 3 Sobel gradient magnitude                            |
| `edges`     | Grayscale → Gaussian blur → Sobel (default; cleaner edges than `sobel`)   |
| `equalize`  | Grayscale → histogram (shared-memory per-block histograms + `atomicAdd`) → CDF lookup table → LUT kernel with the table in shared memory |

## Repository layout

```
src/main.cu         CLI, folder scan, per-image loop, CSV log, summary
src/pipeline.h/.cu  Pipeline class: device buffers, stream, CUDA-event timing, filter chains
src/kernels.cuh/.cu CUDA kernels and their launchers
src/image_io.h/.cpp Image load/save (stb_image, stb_image_write)
src/cuda_check.h    CUDA_CHECK error macro
third_party/stb/    Public-domain stb headers
scripts/get_data.sh Downloads SIPI misc + textures + aerials and converts TIFF → PNG
scripts/tiff_to_png.py, scripts/make_synthetic.py  Helpers (synthetic data is an offline fallback)
Makefile            Build rules (make, make data, make run, make clean)
run.sh              Build, fetch data, run all filters, package proof artifacts
proof/              Logs and before/after samples from a full run
```

## Requirements

- An NVIDIA GPU and the CUDA Toolkit (`nvcc`), for example the Coursera lab
- Linux with `make`, `bash`, `curl`, `tar` and `python3` (Pillow is installed
  automatically if it is missing, to convert the SIPI TIFF files)

## Build

```bash
make                 # builds bin/imgbatch
make ARCH=sm_75      # optional: target a specific GPU architecture
```

## Get the data

```bash
make data            # or ./scripts/get_data.sh
```

This downloads three volumes of the [USC-SIPI image database](https://sipi.usc.edu/database/)
(`misc`, `textures`, `aerials`: about 125 MB, about 140 images) into
`data/raw` and converts them to PNG in `data/images`. Without internet access
it generates 200 synthetic test images instead. You can also point
`--input` at any folder of PNG, JPEG, BMP, TGA, GIF, PGM or PPM files.

## Run

Everything in one step (build → data → all five filters → artifacts):

```bash
./run.sh                    # whole dataset
./run.sh --limit 20         # extra options are passed to imgbatch
```

Or run the program directly:

```bash
./bin/imgbatch --input data/images --output output/edges --filter edges
./bin/imgbatch -i data/images -o output/blur -f blur --sigma 3.0
./bin/imgbatch --help
```

| Option | Meaning | Default |
|--------|---------|---------|
| `-i, --input DIR`  | folder of input images (required) | |
| `-o, --output DIR` | folder for PNG results | `output` |
| `-f, --filter NAME` | `grayscale`, `blur`, `sobel`, `edges`, `equalize` | `edges` |
| `-s, --sigma VALUE` | Gaussian sigma; radius = ceil(3σ), max 15 | `1.5` |
| `-n, --limit N` | process only the first N images | all |
| `-l, --log FILE` | per-image CSV log | `OUTPUT/timings.csv` |
| `-d, --device ID` | CUDA device | `0` |

## Output

- `output/<filter>/<image>_<filter>.png`: one result per input image.
- `logs/timings_<filter>.csv`: per image: size, channels, upload, kernel and
  download time (CUDA events), and mean intensity before and after.
- `logs/run_<filter>.log`: console output with a summary (images, megapixels,
  kernel time, megapixels per second, wall time).
- `proof_of_execution.tar.gz`: `proof/samples/*_before.*` and
  `*_after_<filter>.png` pairs for the first 8 images, the logs and
  `nvidia-smi` output.

## Design notes

- **One allocation for the whole batch.** `Pipeline` keeps its device buffers
  and only reallocates when a larger image arrives. This avoids calling
  `cudaMalloc` and `cudaFree` for every image.
- **Separable blur.** A 2D Gaussian of radius r costs (2r+1)² reads per pixel.
  Splitting it into a row pass and a column pass costs 2(2r+1). The
  intermediate result is kept as float, so rounding twice doesn't add banding.
- **Shared-memory histogram.** 256 bins per block in shared memory means the
  heavily contended atomics go to fast on-chip memory. Each block merges into
  the global histogram once.
- **Timing.** CUDA events bracket the upload, the kernels and the download,
  so the log separates kernel time from PCIe transfer time.
- **Edge handling.** All stencils clamp to the image border, so outputs are
  the same size as inputs.

## Lessons learned

- For small images, the copies cost more than the kernels. Throughput only
  approaches the GPU's limit on the large aerial images. Pinned memory and
  several streams that overlap the copy of image N+1 with the kernels for
  image N would be the next step.
- Disk I/O and PNG encoding on the CPU take most of the wall-clock time. The
  GPU is idle while the CPU decodes the next file.
- Running Sobel directly on raw images picks up texture noise. Blurring
  first (`edges`) gives much cleaner outlines, especially on the texture set.
