# Submission form text

## Project Title
CUDA Batch Image Filter: Gaussian Blur, Sobel Edges and Histogram Equalization on the USC-SIPI Dataset

## Code repository
URL: https://github.com/<your-username>/cuda-image-batch

Title: cuda-image-batch: GPU batch image processing with custom CUDA kernels

Caption: C++/CUDA command-line tool (imgbatch) that processes a whole folder of images on the GPU with hand-written kernels: grayscale, separable Gaussian blur, Sobel edges and histogram equalization. It includes a Makefile, run.sh, a dataset download script and a README with build and run instructions.

## Proof of execution artifacts
Upload `proof_of_execution.tar.gz` (created by `./run.sh`). It contains:
- `proof/logs/run_<filter>.log`: console output for each filter, with one line per image and a summary
- `proof/logs/timings_<filter>.csv`: per-image GPU timings (upload, kernels, download)
- `proof/logs/nvidia-smi.txt`: the GPU the run used
- `proof/samples/<image>_before.png` and `<image>_after_<filter>.png`: before and after pairs

## Code Project Description
I built imgbatch, a CUDA command-line tool that runs an entire folder of images through GPU filters in one execution. The dataset is about 140 images from three volumes of the USC-SIPI image database (misc, textures and aerials). They range from 256×256 to 2250×2250 pixels and include both grayscale and RGB. A script downloads them and converts them from TIFF to PNG. One run processes every image, writes a PNG result for each, and logs the GPU time per image.

All of the GPU work is in my own kernels rather than a library:
- **Grayscale:** one thread per pixel, using BT.601 luma weights.
- **Gaussian blur:** a separable filter. A row pass writes to a float buffer and a column pass writes the 8-bit result. The weights sit in __constant__ memory, so every thread reads them through the constant cache. Splitting the filter cuts the work per pixel from (2r+1)² to 2(2r+1) reads.
- **Sobel:** a 3×3 gradient-magnitude stencil with clamp-to-edge borders. The "edges" filter chains grayscale → blur → Sobel.
- **Histogram equalization:** a histogram kernel in which each block builds a private 256-bin histogram in shared memory with atomicAdd, then merges it into the global histogram once. The host turns the histogram into a CDF lookup table, and a second kernel applies it with the table loaded into shared memory.

The program takes command-line options for the input and output folders, the filter, the blur sigma, an image limit and the GPU device. A Pipeline class allocates the device buffers once and only grows them when a larger image arrives, so there is no cudaMalloc or cudaFree per image. CUDA events time the upload, kernels and download separately.

Results: across the whole dataset, [N] images and [X] megapixels were processed per filter in one run. The edges filter took [Y] ms of total kernel time, about [Z] megapixels per second. (Fill these in from the Summary lines in proof/logs/run_*.log.)

Lessons learned:
- For small images, the time spent copying data to and from the GPU is larger than the kernel time. The GPU only gets close to full use on the large aerial images. Overlapping the copy of the next image with the kernels for the current one, using pinned memory and several streams, is the obvious next step.
- Most of the wall-clock time is CPU work, decoding and encoding PNGs, while the GPU waits. In a production pipeline the decoding should run on separate threads.
- Sobel on raw images responds strongly to texture and noise. Blurring first gives much cleaner edges, which is clear in the textures set.
- Keeping the blur's intermediate result as float avoids rounding twice, and clamping at the borders keeps every output the same size as its input.
