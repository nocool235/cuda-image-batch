// GPU processing pipeline. See pipeline.h.

#include "pipeline.h"

#include <cmath>

#include "cuda_check.h"
#include "kernels.cuh"

namespace imgproc {
namespace {

constexpr int kMaxChannels = 3;

struct FilterEntry {
  Filter filter;
  const char* name;
};

constexpr FilterEntry kFilters[] = {
    {Filter::kGrayscale, "grayscale"}, {Filter::kBlur, "blur"},
    {Filter::kSobel, "sobel"},         {Filter::kEdges, "edges"},
    {Filter::kEqualize, "equalize"},
};

}  // namespace

bool ParseFilter(const std::string& name, Filter* filter) {
  for (const FilterEntry& entry : kFilters) {
    if (name == entry.name) {
      *filter = entry.filter;
      return true;
    }
  }
  return false;
}

const char* FilterName(Filter filter) {
  for (const FilterEntry& entry : kFilters) {
    if (entry.filter == filter) return entry.name;
  }
  return "unknown";
}

Pipeline::Pipeline(Filter filter, float sigma) : filter_(filter) {
  CUDA_CHECK(cudaStreamCreate(&stream_));
  for (cudaEvent_t& event : events_) CUDA_CHECK(cudaEventCreate(&event));
  CUDA_CHECK(cudaMalloc(&d_histogram_, sizeof(unsigned int) * kHistogramBins));
  CUDA_CHECK(cudaMalloc(&d_lut_, kHistogramBins));
  blur_radius_ = UploadGaussianWeights(sigma);
}

Pipeline::~Pipeline() {
  FreeBuffers();
  cudaFree(d_histogram_);
  cudaFree(d_lut_);
  for (cudaEvent_t event : events_) cudaEventDestroy(event);
  cudaStreamDestroy(stream_);
}

void Pipeline::FreeBuffers() {
  cudaFree(d_input_);
  cudaFree(d_gray_);
  cudaFree(d_scratch_);
  cudaFree(d_output_);
  cudaFree(d_temp_);
  d_input_ = d_gray_ = d_scratch_ = d_output_ = nullptr;
  d_temp_ = nullptr;
  capacity_pixels_ = 0;
}

void Pipeline::Reserve(size_t num_pixels) {
  if (num_pixels <= capacity_pixels_) return;
  FreeBuffers();
  size_t color_bytes = num_pixels * kMaxChannels;
  CUDA_CHECK(cudaMalloc(&d_input_, color_bytes));
  CUDA_CHECK(cudaMalloc(&d_gray_, num_pixels));
  CUDA_CHECK(cudaMalloc(&d_scratch_, color_bytes));
  CUDA_CHECK(cudaMalloc(&d_output_, color_bytes));
  CUDA_CHECK(cudaMalloc(&d_temp_, color_bytes * sizeof(float)));
  capacity_pixels_ = num_pixels;
}

void Pipeline::Equalize(const uint8_t* gray, uint8_t* output,
                        size_t num_pixels) {
  LaunchHistogram(gray, num_pixels, d_histogram_, stream_);
  unsigned int histogram[kHistogramBins];
  CUDA_CHECK(cudaMemcpyAsync(histogram, d_histogram_, sizeof(histogram),
                             cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  // Classic equalization: map each level through the normalized CDF,
  // starting from the first non-empty bin.
  size_t cdf = 0;
  size_t cdf_min = 0;
  uint8_t lut[kHistogramBins];
  for (int level = 0; level < kHistogramBins; ++level) {
    cdf += histogram[level];
    if (cdf_min == 0) cdf_min = cdf;
    size_t range = num_pixels - cdf_min;
    double scaled =
        range == 0 ? level : 255.0 * (cdf - cdf_min) / static_cast<double>(range);
    lut[level] = static_cast<uint8_t>(std::lround(scaled));
  }
  CUDA_CHECK(cudaMemcpyAsync(d_lut_, lut, sizeof(lut), cudaMemcpyHostToDevice,
                             stream_));
  LaunchApplyLut(gray, d_lut_, output, num_pixels, stream_);
  // The lookup table lives on this function's stack; wait until the copy
  // has finished reading it.
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Pipeline::Process(const Image& input, Image* output, GpuTiming* timing) {
  const int width = input.width;
  const int height = input.height;
  const int channels = input.channels;
  const size_t num_pixels = static_cast<size_t>(width) * height;
  Reserve(num_pixels);

  CUDA_CHECK(cudaEventRecord(events_[0], stream_));
  CUDA_CHECK(cudaMemcpyAsync(d_input_, input.pixels.data(),
                             num_pixels * channels, cudaMemcpyHostToDevice,
                             stream_));
  CUDA_CHECK(cudaEventRecord(events_[1], stream_));

  const uint8_t* result = d_output_;
  int output_channels = 1;
  switch (filter_) {
    case Filter::kGrayscale:
      LaunchRgbToGray(d_input_, channels, d_gray_, width, height, stream_);
      result = d_gray_;
      break;
    case Filter::kBlur:
      LaunchGaussianBlur(d_input_, channels, d_temp_, d_output_, width, height,
                         blur_radius_, stream_);
      output_channels = channels;
      break;
    case Filter::kSobel:
      LaunchRgbToGray(d_input_, channels, d_gray_, width, height, stream_);
      LaunchSobel(d_gray_, d_output_, width, height, stream_);
      break;
    case Filter::kEdges:
      // Smoothing before Sobel suppresses noise and texture, leaving the
      // stronger structural edges.
      LaunchRgbToGray(d_input_, channels, d_gray_, width, height, stream_);
      LaunchGaussianBlur(d_gray_, 1, d_temp_, d_scratch_, width, height,
                         blur_radius_, stream_);
      LaunchSobel(d_scratch_, d_output_, width, height, stream_);
      break;
    case Filter::kEqualize:
      LaunchRgbToGray(d_input_, channels, d_gray_, width, height, stream_);
      Equalize(d_gray_, d_output_, num_pixels);
      break;
  }
  CUDA_CHECK(cudaEventRecord(events_[2], stream_));

  output->width = width;
  output->height = height;
  output->channels = output_channels;
  output->pixels.resize(num_pixels * output_channels);
  CUDA_CHECK(cudaMemcpyAsync(output->pixels.data(), result,
                             output->pixels.size(), cudaMemcpyDeviceToHost,
                             stream_));
  CUDA_CHECK(cudaEventRecord(events_[3], stream_));
  CUDA_CHECK(cudaEventSynchronize(events_[3]));

  CUDA_CHECK(cudaEventElapsedTime(&timing->upload_ms, events_[0], events_[1]));
  CUDA_CHECK(cudaEventElapsedTime(&timing->kernels_ms, events_[1], events_[2]));
  CUDA_CHECK(
      cudaEventElapsedTime(&timing->download_ms, events_[2], events_[3]));
}

}  // namespace imgproc
