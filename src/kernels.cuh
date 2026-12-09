// CUDA image-processing kernels and their host-side launchers.
//
// All images are 8-bit, row-major and interleaved (1 or 3 channels).
// Every launcher is asynchronous on the given stream.

#ifndef CUDA_IMAGE_BATCH_SRC_KERNELS_CUH_
#define CUDA_IMAGE_BATCH_SRC_KERNELS_CUH_

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace imgproc {

// Largest Gaussian radius supported; the weights live in constant memory.
constexpr int kMaxGaussianRadius = 15;
constexpr int kMaxGaussianTaps = 2 * kMaxGaussianRadius + 1;
constexpr int kHistogramBins = 256;

// Computes normalized 1D Gaussian weights for `sigma`, copies them to
// constant memory and returns the radius used (ceil(3 * sigma), clamped to
// [1, kMaxGaussianRadius]).
int UploadGaussianWeights(float sigma);

// Converts an interleaved image with `channels` (1 or 3) to grayscale using
// ITU-R BT.601 luma weights. A 1-channel input is copied unchanged.
void LaunchRgbToGray(const uint8_t* input, int channels, uint8_t* gray,
                     int width, int height, cudaStream_t stream);

// Separable Gaussian blur: a horizontal pass into the float buffer `temp`
// followed by a vertical pass into `output`. Works on 1 or 3 channels.
// `temp` must hold width * height * channels floats.
void LaunchGaussianBlur(const uint8_t* input, int channels, float* temp,
                        uint8_t* output, int width, int height, int radius,
                        cudaStream_t stream);

// Sobel gradient magnitude of a 1-channel image, clamped to [0, 255].
void LaunchSobel(const uint8_t* gray, uint8_t* output, int width, int height,
                 cudaStream_t stream);

// Clears `histogram` (kHistogramBins counters) and fills it with the pixel
// counts of `gray`, using per-block shared-memory histograms.
void LaunchHistogram(const uint8_t* gray, size_t num_pixels,
                     unsigned int* histogram, cudaStream_t stream);

// output[i] = lut[input[i]] for a 256-entry lookup table.
void LaunchApplyLut(const uint8_t* input, const uint8_t* lut, uint8_t* output,
                    size_t num_pixels, cudaStream_t stream);

}  // namespace imgproc

#endif  // CUDA_IMAGE_BATCH_SRC_KERNELS_CUH_
