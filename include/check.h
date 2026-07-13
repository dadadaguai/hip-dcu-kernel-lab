#pragma once

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err = call;                                                 \
        if (err != hipSuccess) {                                               \
            fprintf(stderr,                                                    \
                    "[HIP ERROR] %s:%d: %s (code=%d, %s)\n",                  \
                    __FILE__, __LINE__, #call,                                 \
                    (int)err, hipGetErrorString(err));                         \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define HIP_CHECK_LAST()                                                       \
    do {                                                                       \
        hipError_t err = hipGetLastError();                                    \
        if (err != hipSuccess) {                                               \
            fprintf(stderr,                                                    \
                    "[HIP ERROR] %s:%d: %s\n",                                 \
                    __FILE__, __LINE__, hipGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define HIP_CHECK_KERNEL()                                                     \
    HIP_CHECK(hipDeviceSynchronize());                                         \
    HIP_CHECK_LAST();
