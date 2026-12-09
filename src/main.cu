// imgbatch: processes every image in a folder with CUDA kernels.
//
// Example:
//   ./bin/imgbatch --input data/images --output output/edges --filter edges

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda_check.h"
#include "image_io.h"
#include "pipeline.h"

namespace {

using imgproc::Filter;
using imgproc::GpuTiming;
using imgproc::Image;

struct Options {
  std::string input_dir;
  std::string output_dir = "output";
  std::string log_path;  // Defaults to <output_dir>/timings.csv.
  Filter filter = Filter::kEdges;
  float sigma = 1.5f;
  int limit = 0;  // 0 means every image.
  int device = 0;
};

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s --input DIR [options]\n"
      "\n"
      "Runs every image in DIR through a CUDA filter and writes PNG results.\n"
      "\n"
      "Options:\n"
      "  -i, --input DIR     folder of input images (png, jpg, bmp, tga, gif,\n"
      "                      pgm, ppm); required\n"
      "  -o, --output DIR    folder for results (default: output)\n"
      "  -f, --filter NAME   grayscale | blur | sobel | edges | equalize\n"
      "                      (default: edges = grayscale + blur + sobel)\n"
      "  -s, --sigma VALUE   Gaussian sigma for blur and edges (default 1.5)\n"
      "  -n, --limit N       process at most N images (default: all)\n"
      "  -l, --log FILE      per-image CSV log (default: OUTPUT/timings.csv)\n"
      "  -d, --device ID     CUDA device to use (default 0)\n"
      "  -h, --help          show this help\n",
      program);
}

bool ParseArgs(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
      return false;
    }
    std::string value = argv[++i];
    if (arg == "-i" || arg == "--input") {
      options->input_dir = value;
    } else if (arg == "-o" || arg == "--output") {
      options->output_dir = value;
    } else if (arg == "-l" || arg == "--log") {
      options->log_path = value;
    } else if (arg == "-f" || arg == "--filter") {
      if (!imgproc::ParseFilter(value, &options->filter)) {
        std::fprintf(stderr, "Unknown filter: %s\n", value.c_str());
        return false;
      }
    } else if (arg == "-s" || arg == "--sigma") {
      options->sigma = std::strtof(value.c_str(), nullptr);
      if (options->sigma <= 0.0f) {
        std::fprintf(stderr, "Sigma must be positive\n");
        return false;
      }
    } else if (arg == "-n" || arg == "--limit") {
      options->limit = std::atoi(value.c_str());
    } else if (arg == "-d" || arg == "--device") {
      options->device = std::atoi(value.c_str());
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
      return false;
    }
  }
  if (options->input_dir.empty()) {
    std::fprintf(stderr, "--input is required\n");
    return false;
  }
  if (options->log_path.empty()) {
    options->log_path = options->output_dir + "/timings.csv";
  }
  return true;
}

// Creates `path` and any missing parent folders, like `mkdir -p`.
bool MakeDirectories(const std::string& path) {
  for (size_t pos = 1; pos <= path.size(); ++pos) {
    if (pos != path.size() && path[pos] != '/') continue;
    std::string prefix = path.substr(0, pos);
    if (mkdir(prefix.c_str(), 0755) != 0 && errno != EEXIST) return false;
  }
  return true;
}

// Returns the supported image files in `dir`, sorted by name.
std::vector<std::string> ListImages(const std::string& dir) {
  std::vector<std::string> names;
  DIR* handle = opendir(dir.c_str());
  if (handle == nullptr) return names;
  while (dirent* entry = readdir(handle)) {
    std::string name = entry->d_name;
    if (name[0] != '.' && imgproc::HasSupportedExtension(name)) {
      names.push_back(name);
    }
  }
  closedir(handle);
  std::sort(names.begin(), names.end());
  return names;
}

std::string Stem(const std::string& file_name) {
  size_t dot = file_name.find_last_of('.');
  return dot == std::string::npos ? file_name : file_name.substr(0, dot);
}

double MeanIntensity(const Image& image) {
  if (image.pixels.empty()) return 0.0;
  double sum = 0.0;
  for (uint8_t value : image.pixels) sum += value;
  return sum / image.pixels.size();
}

void PrintDevice(int device) {
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  std::printf("GPU %d: %s, compute %d.%d, %d SMs, %.0f MiB\n", device,
              props.name, props.major, props.minor, props.multiProcessorCount,
              props.totalGlobalMem / (1024.0 * 1024.0));
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!ParseArgs(argc, argv, &options)) {
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }

  std::vector<std::string> files = ListImages(options.input_dir);
  if (files.empty()) {
    std::fprintf(stderr, "No supported images found in %s\n",
                 options.input_dir.c_str());
    return EXIT_FAILURE;
  }
  if (options.limit > 0 && files.size() > static_cast<size_t>(options.limit)) {
    files.resize(options.limit);
  }
  if (!MakeDirectories(options.output_dir)) {
    std::fprintf(stderr, "Cannot create %s\n", options.output_dir.c_str());
    return EXIT_FAILURE;
  }
  FILE* log = std::fopen(options.log_path.c_str(), "w");
  if (log == nullptr) {
    std::fprintf(stderr, "Cannot write %s\n", options.log_path.c_str());
    return EXIT_FAILURE;
  }
  std::fprintf(log,
               "index,file,width,height,channels,filter,upload_ms,kernels_ms,"
               "download_ms,gpu_total_ms,mean_in,mean_out,output\n");

  CUDA_CHECK(cudaSetDevice(options.device));
  PrintDevice(options.device);
  imgproc::Pipeline pipeline(options.filter, options.sigma);
  const char* filter_name = imgproc::FilterName(options.filter);
  std::printf("Filter: %s (sigma %.2f, radius %d)\n", filter_name,
              options.sigma, pipeline.blur_radius());
  std::printf("Input:  %s (%zu images)\nOutput: %s\n\n",
              options.input_dir.c_str(), files.size(),
              options.output_dir.c_str());

  auto wall_start = std::chrono::steady_clock::now();
  int processed = 0;
  int failed = 0;
  double total_megapixels = 0.0;
  double total_kernels_ms = 0.0;
  double total_gpu_ms = 0.0;
  Image input;
  Image output;
  for (size_t i = 0; i < files.size(); ++i) {
    const std::string& name = files[i];
    std::string error;
    if (!imgproc::LoadImage(options.input_dir + "/" + name, &input, &error)) {
      std::fprintf(stderr, "[%4zu/%zu] SKIP %s: %s\n", i + 1, files.size(),
                   name.c_str(), error.c_str());
      ++failed;
      continue;
    }
    GpuTiming timing;
    pipeline.Process(input, &output, &timing);

    std::string out_name = Stem(name) + "_" + filter_name + ".png";
    if (!imgproc::SavePng(options.output_dir + "/" + out_name, output)) {
      std::fprintf(stderr, "[%4zu/%zu] FAIL writing %s\n", i + 1,
                   files.size(), out_name.c_str());
      ++failed;
      continue;
    }
    ++processed;
    double megapixels = input.width * static_cast<double>(input.height) / 1e6;
    total_megapixels += megapixels;
    total_kernels_ms += timing.kernels_ms;
    total_gpu_ms += timing.TotalMs();
    std::printf("[%4zu/%zu] %-24s %5dx%-5d c=%d  kernels %7.3f ms  "
                "total %7.3f ms -> %s\n",
                i + 1, files.size(), name.c_str(), input.width, input.height,
                input.channels, timing.kernels_ms, timing.TotalMs(),
                out_name.c_str());
    std::fprintf(log, "%zu,%s,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%s\n",
                 i + 1, name.c_str(), input.width, input.height,
                 input.channels, filter_name, timing.upload_ms,
                 timing.kernels_ms, timing.download_ms, timing.TotalMs(),
                 MeanIntensity(input), MeanIntensity(output),
                 out_name.c_str());
  }
  std::fclose(log);
  double wall_s = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - wall_start)
                      .count();

  std::printf("\n=== Summary (%s) ===\n", filter_name);
  std::printf("Images processed : %d (failed %d)\n", processed, failed);
  std::printf("Pixels processed : %.2f megapixels\n", total_megapixels);
  std::printf("GPU kernel time  : %.2f ms (%.1f megapixels/s)\n",
              total_kernels_ms,
              total_kernels_ms > 0 ? total_megapixels / (total_kernels_ms / 1e3)
                                   : 0.0);
  std::printf("GPU incl. copies : %.2f ms\n", total_gpu_ms);
  std::printf("Wall time        : %.2f s (includes disk I/O and PNG encode)\n",
              wall_s);
  std::printf("Log              : %s\n", options.log_path.c_str());
  return processed > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
