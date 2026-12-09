// Error-checking helper for CUDA runtime calls.

#ifndef CUDA_IMAGE_BATCH_SRC_CUDA_CHECK_H_
#define CUDA_IMAGE_BATCH_SRC_CUDA_CHECK_H_

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

// Aborts with the file, line and CUDA error string when `call` fails.
#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t cuda_check_error_ = (call);                                \
    if (cuda_check_error_ != cudaSuccess) {                                \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in %s\n", __FILE__, \
                   __LINE__, cudaGetErrorString(cuda_check_error_),        \
                   #call);                                                 \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

#endif  // CUDA_IMAGE_BATCH_SRC_CUDA_CHECK_H_
