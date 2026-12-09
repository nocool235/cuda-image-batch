// Image loading and saving. See image_io.h.

#include "image_io.h"

#include <algorithm>
#include <cctype>
#include <cstring>

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

namespace imgproc {

bool LoadImage(const std::string& path, Image* image, std::string* error) {
  int width = 0;
  int height = 0;
  int file_channels = 0;
  if (!stbi_info(path.c_str(), &width, &height, &file_channels)) {
    *error = stbi_failure_reason();
    return false;
  }
  int wanted_channels = (file_channels <= 2) ? 1 : 3;
  int ignored_channels = 0;
  stbi_uc* data = stbi_load(path.c_str(), &width, &height, &ignored_channels,
                            wanted_channels);
  if (data == nullptr) {
    *error = stbi_failure_reason();
    return false;
  }
  image->width = width;
  image->height = height;
  image->channels = wanted_channels;
  size_t bytes = static_cast<size_t>(width) * height * wanted_channels;
  image->pixels.assign(data, data + bytes);
  stbi_image_free(data);
  return true;
}

bool SavePng(const std::string& path, const Image& image) {
  int stride = image.width * image.channels;
  return stbi_write_png(path.c_str(), image.width, image.height,
                        image.channels, image.pixels.data(), stride) != 0;
}

bool HasSupportedExtension(const std::string& path) {
  static const char* const kExtensions[] = {".png", ".jpg", ".jpeg", ".bmp",
                                            ".tga", ".gif", ".pgm", ".ppm"};
  size_t dot = path.find_last_of('.');
  if (dot == std::string::npos) return false;
  std::string extension = path.substr(dot);
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  for (const char* candidate : kExtensions) {
    if (extension == candidate) return true;
  }
  return false;
}

}  // namespace imgproc
