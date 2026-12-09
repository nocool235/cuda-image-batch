// Loading and saving 8-bit images (wraps the stb single-header libraries).

#ifndef CUDA_IMAGE_BATCH_SRC_IMAGE_IO_H_
#define CUDA_IMAGE_BATCH_SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace imgproc {

// An 8-bit interleaved image with 1 (gray) or 3 (RGB) channels.
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<uint8_t> pixels;
};

// Loads PNG, JPEG, BMP, TGA, GIF or PGM/PPM. Gray and gray+alpha files
// become 1 channel; everything else becomes 3-channel RGB (alpha dropped).
// Returns false and sets `error` on failure.
bool LoadImage(const std::string& path, Image* image, std::string* error);

// Writes `image` as a PNG. Returns false on failure.
bool SavePng(const std::string& path, const Image& image);

// True if the file extension is one LoadImage understands.
bool HasSupportedExtension(const std::string& path);

}  // namespace imgproc

#endif  // CUDA_IMAGE_BATCH_SRC_IMAGE_IO_H_
