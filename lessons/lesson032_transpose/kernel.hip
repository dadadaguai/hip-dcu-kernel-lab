#include <hip/hip_runtime.h>

// TODO: 实现 transpose kernel
__global__ void transpose_kernel(const float* src, float* dst, int rows, int cols) {
    // int x = blockIdx.x * blockDim.x + threadIdx.x; // col
    // int y = blockIdx.y * blockDim.y + threadIdx.y; // row
    // if (x < cols && y < rows) dst[x * rows + y] = src[y * cols + x];
}

void transpose_gpu(const float* d_src, float* d_dst, int rows, int cols) {
    // dim3 block(16, 16);
    // dim3 grid((cols+15)/16, (rows+15)/16);
    // transpose_kernel<<<grid, block>>>(d_src, d_dst, rows, cols);
}
