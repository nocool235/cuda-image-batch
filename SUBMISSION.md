# Submission form text

## Project Title
CUDA Batch Image Filter: Gaussian Blur, Sobel Edges and Histogram Equalization on the USC-SIPI Dataset

## Code repository
URL: https://github.com/nocool235/cuda-image-batch

Title: cuda-image-batch: GPU batch image processing with custom CUDA kernels

Caption: C++/CUDA command-line tool (imgbatch) that processes a whole folder of images on the GPU with hand-written kernels: grayscale, separable Gaussian blur, Sobel edges and histogram equalization. It includes a Makefile, run.sh, a dataset download script and a README with build and run instructions.

## Proof of execution artifacts
Upload `proof_of_execution.tar.gz` (created by `./run.sh`). It contains:
- `proof/logs/run_<filter>.log`: console output for each filter, with one line per image and a summary
- `proof/logs/timings_<filter>.csv`: per-image GPU timings (upload, kernels, download)
- `proof/logs/nvidia-smi.txt`: the GPU the run used
- `proof/samples/<image>_before.png` and `<image>_after_<filter>.png`: before and after pairs

## Code Project Description
I built imgbatch, a CUDA command-line tool that runs an entire folder of images through GPU filters in one execution. The dataset is 141 images from three volumes of the USC-SIPI image database (39 misc, 64 textures and 38 aerials). They range from 256×256 to 2250×2250 pixels; 90 are grayscale and 51 are RGB. A script downloads them and converts them from TIFF to PNG. One run processes every image, writes a PNG result for each, and logs the GPU time per image.

All of the GPU work is in my own kernels rather than a library:
- **Grayscale:** one thread per pixel, using BT.601 luma weights.
- **Gaussian blur:** a separable filter. A row pass writes to a float buffer and a column pass writes the 8-bit result. The weights sit in __constant__ memory, so every thread reads them through the constant cache. Splitting the filter cuts the work per pixel from (2r+1)² to 2(2r+1) reads.
- **Sobel:** a 3×3 gradient-magnitude stencil with clamp-to-edge borders. The "edges" filter chains grayscale → blur → Sobel.
- **Histogram equalization:** a histogram kernel in which each block builds a private 256-bin histogram in shared memory with atomicAdd, then merges it into the global histogram once. The host turns the histogram into a CDF lookup table, and a second kernel applies it with the table loaded into shared memory.

The program takes command-line options for the input and output folders, the filter, the blur sigma, an image limit and the GPU device. A Pipeline class allocates the device buffers once and only grows them when a larger image arrives, so there is no cudaMalloc or cudaFree per image. CUDA events time the upload, kernels and download separately.

Results: I ran it on a Tesla T4 in Google Colab. Each filter processed all 141 images (80.69 megapixels) in one execution, with no failures. Total GPU kernel time per filter across the whole dataset:

| Filter | Kernel time | Throughput | GPU time incl. copies | Wall time |
|---|---|---|---|---|
| grayscale | 4.35 ms | 18,531 MP/s | 76.63 ms | 11.06 s |
| blur | 32.41 ms | 2,490 MP/s | 115.59 ms | 16.61 s |
| sobel | 8.60 ms | 9,383 MP/s | 78.72 ms | 10.54 s |
| edges | 28.03 ms | 2,878 MP/s | 94.93 ms | 10.49 s |
| equalize | 14.47 ms | 5,578 MP/s | 84.04 ms | 10.60 s |

Problems I ran into:
- My laptop has an NVIDIA GPU but no CUDA toolkit, and the code targets Linux, so I wrote it without being able to compile it locally and ran it on Google Colab.
- Colab at first had no free GPU and offered a CPU-only runtime. There the build failed with "nvcc: No such file or directory", because Colab only installs the CUDA toolkit on GPU runtimes. Switching the runtime to a T4 GPU fixed it, and run.sh now saves nvidia-smi output to the logs, so the proof shows which GPU ran the code.

Lessons learned:
- Copying data to and from the GPU took longer than the kernels for every filter and every image size: 59–96% of the GPU time was copies. These filters do very little arithmetic per byte, so they are limited by memory transfer. Overlapping the copy of the next image with the kernels for the current one, using pinned memory and several streams, is the obvious next step.
- Small images do not fill the GPU. The grayscale kernel ran at about 5,400 megapixels per second on 256×256 images but about 21,500 on 1024×1024 images, because a small image does not launch enough blocks to keep all 40 SMs busy. Batching several small images into one launch would help.
- Almost all of the wall-clock time is CPU work, decoding and encoding PNGs, while the GPU waits: about 0.1 s of GPU time against 10–17 s of wall time per filter. In a production pipeline the decoding should run on separate threads.
- Sobel on raw images responds strongly to texture and noise. On the textures set the mean Sobel output was 117.5, and blurring first (the edges filter) brought it down to 69.9, leaving cleaner, more continuous edges.
- Keeping the blur's intermediate result as float avoids rounding twice, and clamping at the borders keeps every output the same size as its input.
