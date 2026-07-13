#include <hip/hip_runtime.h>

// TODO: 实现 matrix_copy kernel
__global__ void matrix_copy_kernel(const float* src, float* dst, int total) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < total) dst[idx] = src[idx];
}

void matrix_copy_gpu(const float* d_src, float* d_dst, int rows, int cols) {
    int total = rows * cols;
    int bs = 256, gs = (total + bs - 1) / bs;
    // matrix_copy_kernel<<<gs, bs>>>(d_src, d_dst, total);
}
