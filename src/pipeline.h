// Runs one image through a chosen chain of GPU kernels.

#ifndef CUDA_IMAGE_BATCH_SRC_PIPELINE_H_
#define CUDA_IMAGE_BATCH_SRC_PIPELINE_H_

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "image_io.h"

namespace imgproc {

enum class Filter { kGrayscale, kBlur, kSobel, kEdges, kEqualize };

// Parses "grayscale", "blur", "sobel", "edges" or "equalize".
bool ParseFilter(const std::string& name, Filter* filter);
const char* FilterName(Filter filter);

// Milliseconds measured with CUDA events for one image.
struct GpuTiming {
  float upload_ms = 0.0f;    // Host-to-device copy.
  float kernels_ms = 0.0f;   // All kernels for the filter.
  float download_ms = 0.0f;  // Device-to-host copy.
  float TotalMs() const { return upload_ms + kernels_ms + download_ms; }
};

// Owns the device buffers and CUDA stream and reuses them across images,
// growing only when a larger image arrives.
class Pipeline {
 public:
  Pipeline(Filter filter, float sigma);
  ~Pipeline();

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  // Processes `input` on the GPU and writes the result to `output`.
  void Process(const Image& input, Image* output, GpuTiming* timing);

  int blur_radius() const { return blur_radius_; }

 private:
  void Reserve(size_t num_pixels);
  void FreeBuffers();
  // Builds the histogram-equalization lookup table on the GPU input `gray`.
  void Equalize(const uint8_t* gray, uint8_t* output, size_t num_pixels);

  Filter filter_;
  int blur_radius_ = 1;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t events_[4] = {};

  size_t capacity_pixels_ = 0;
  uint8_t* d_input_ = nullptr;    // Up to 3 channels.
  uint8_t* d_gray_ = nullptr;     // 1 channel.
  uint8_t* d_scratch_ = nullptr;  // Up to 3 channels.
  uint8_t* d_output_ = nullptr;   // Up to 3 channels.
  float* d_temp_ = nullptr;       // Up to 3 channels, float.
  unsigned int* d_histogram_ = nullptr;
  uint8_t* d_lut_ = nullptr;
};

}  // namespace imgproc

#endif  // CUDA_IMAGE_BATCH_SRC_PIPELINE_H_
