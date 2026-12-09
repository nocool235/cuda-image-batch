// CUDA image-processing kernels. See kernels.cuh for the interface.

#include "kernels.cuh"

#include <algorithm>
#include <cmath>

#include "cuda_check.h"

namespace imgproc {

// Gaussian weights shared by every thread; read through the constant cache.
__constant__ float c_gaussian_weights[kMaxGaussianTaps];

namespace {

constexpr int kTileDim = 16;      // 16 x 16 threads for 2D kernels.
constexpr int kThreads1d = 256;   // Threads per block for 1D kernels.
constexpr int kMaxBlocks1d = 1024;

dim3 Grid2d(int width, int height) {
  return dim3((width + kTileDim - 1) / kTileDim,
              (height + kTileDim - 1) / kTileDim);
}

int Blocks1d(size_t count) {
  size_t blocks = (count + kThreads1d - 1) / kThreads1d;
  return static_cast<int>(std::min<size_t>(blocks, kMaxBlocks1d));
}

__device__ __forceinline__ int ClampIndex(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

__device__ __forceinline__ uint8_t ToByte(float value) {
  return static_cast<uint8_t>(fminf(fmaxf(value + 0.5f, 0.0f), 255.0f));
}

// Reads a pixel with clamp-to-edge addressing.
__device__ __forceinline__ float PixelAt(const uint8_t* image, int width,
                                         int height, int x, int y) {
  x = ClampIndex(x, 0, width - 1);
  y = ClampIndex(y, 0, height - 1);
  return static_cast<float>(image[static_cast<size_t>(y) * width + x]);
}

__global__ void RgbToGrayKernel(const uint8_t* input, int channels,
                                uint8_t* gray, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  size_t index = static_cast<size_t>(y) * width + x;
  if (channels == 1) {
    gray[index] = input[index];
    return;
  }
  const uint8_t* pixel = input + index * channels;
  float luma = 0.299f * pixel[0] + 0.587f * pixel[1] + 0.114f * pixel[2];
  gray[index] = ToByte(luma);
}

// Horizontal Gaussian pass: 8-bit in, float out (keeps precision between
// the two passes).
__global__ void BlurRowsKernel(const uint8_t* input, int channels,
                               float* output, int width, int height,
                               int radius) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  size_t row = static_cast<size_t>(y) * width;
  for (int c = 0; c < channels; ++c) {
    float sum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
      int sx = ClampIndex(x + k, 0, width - 1);
      sum += c_gaussian_weights[k + radius] * input[(row + sx) * channels + c];
    }
    output[(row + x) * channels + c] = sum;
  }
}

// Vertical Gaussian pass: float in, 8-bit out.
__global__ void BlurColumnsKernel(const float* input, int channels,
                                  uint8_t* output, int width, int height,
                                  int radius) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  for (int c = 0; c < channels; ++c) {
    float sum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
      size_t sy = ClampIndex(y + k, 0, height - 1);
      sum += c_gaussian_weights[k + radius] *
             input[(sy * width + x) * channels + c];
    }
    output[(static_cast<size_t>(y) * width + x) * channels + c] = ToByte(sum);
  }
}

__global__ void SobelKernel(const uint8_t* gray, uint8_t* output, int width,
                            int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  float top_left = PixelAt(gray, width, height, x - 1, y - 1);
  float top = PixelAt(gray, width, height, x, y - 1);
  float top_right = PixelAt(gray, width, height, x + 1, y - 1);
  float left = PixelAt(gray, width, height, x - 1, y);
  float right = PixelAt(gray, width, height, x + 1, y);
  float bottom_left = PixelAt(gray, width, height, x - 1, y + 1);
  float bottom = PixelAt(gray, width, height, x, y + 1);
  float bottom_right = PixelAt(gray, width, height, x + 1, y + 1);
  float gx = (top_right + 2.0f * right + bottom_right) -
             (top_left + 2.0f * left + bottom_left);
  float gy = (bottom_left + 2.0f * bottom + bottom_right) -
             (top_left + 2.0f * top + top_right);
  output[static_cast<size_t>(y) * width + x] = ToByte(sqrtf(gx * gx + gy * gy));
}

// Each block builds a private histogram in shared memory, then merges it
// into the global one; this keeps most atomics on fast shared memory.
__global__ void HistogramKernel(const uint8_t* gray, size_t num_pixels,
                                unsigned int* histogram) {
  __shared__ unsigned int block_histogram[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    block_histogram[i] = 0;
  }
  __syncthreads();
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_pixels; i += stride) {
    atomicAdd(&block_histogram[gray[i]], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    if (block_histogram[i] != 0) atomicAdd(&histogram[i], block_histogram[i]);
  }
}

__global__ void ApplyLutKernel(const uint8_t* input, const uint8_t* lut,
                               uint8_t* output, size_t num_pixels) {
  __shared__ uint8_t shared_lut[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    shared_lut[i] = lut[i];
  }
  __syncthreads();
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_pixels; i += stride) {
    output[i] = shared_lut[input[i]];
  }
}

}  // namespace

int UploadGaussianWeights(float sigma) {
  int radius = static_cast<int>(std::ceil(3.0f * sigma));
  radius = std::max(1, std::min(radius, kMaxGaussianRadius));
  float weights[kMaxGaussianTaps];
  float total = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    float weight = std::exp(-(k * k) / (2.0f * sigma * sigma));
    weights[k + radius] = weight;
    total += weight;
  }
  for (int i = 0; i < 2 * radius + 1; ++i) weights[i] /= total;
  CUDA_CHECK(cudaMemcpyToSymbol(c_gaussian_weights, weights,
                                sizeof(float) * (2 * radius + 1)));
  return radius;
}

void LaunchRgbToGray(const uint8_t* input, int channels, uint8_t* gray,
                     int width, int height, cudaStream_t stream) {
  RgbToGrayKernel<<<Grid2d(width, height), dim3(kTileDim, kTileDim), 0,
                    stream>>>(input, channels, gray, width, height);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchGaussianBlur(const uint8_t* input, int channels, float* temp,
                        uint8_t* output, int width, int height, int radius,
                        cudaStream_t stream) {
  dim3 grid = Grid2d(width, height);
  dim3 block(kTileDim, kTileDim);
  BlurRowsKernel<<<grid, block, 0, stream>>>(input, channels, temp, width,
                                             height, radius);
  CUDA_CHECK(cudaGetLastError());
  BlurColumnsKernel<<<grid, block, 0, stream>>>(temp, channels, output, width,
                                                height, radius);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSobel(const uint8_t* gray, uint8_t* output, int width, int height,
                 cudaStream_t stream) {
  SobelKernel<<<Grid2d(width, height), dim3(kTileDim, kTileDim), 0, stream>>>(
      gray, output, width, height);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchHistogram(const uint8_t* gray, size_t num_pixels,
                     unsigned int* histogram, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(histogram, 0,
                             sizeof(unsigned int) * kHistogramBins, stream));
  HistogramKernel<<<Blocks1d(num_pixels), kThreads1d, 0, stream>>>(
      gray, num_pixels, histogram);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchApplyLut(const uint8_t* input, const uint8_t* lut, uint8_t* output,
                    size_t num_pixels, cudaStream_t stream) {
  ApplyLutKernel<<<Blocks1d(num_pixels), kThreads1d, 0, stream>>>(
      input, lut, output, num_pixels);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace imgproc
