#include <hip/hip_runtime.h>

// TODO: 实现 permute kernel (2D 维度交换)
__global__ void permute_kernel(const float* src, float* dst, int rows, int cols) {
    // int r = blockIdx.y * blockDim.y + threadIdx.y;
    // int c = blockIdx.x * blockDim.x + threadIdx.x;
    // if (r < rows && c < cols) dst[c * rows + r] = src[r * cols + c];
}

void permute_gpu(const float* d_src, float* d_dst, int rows, int cols) {
    // dim3 block(16, 16);
    // dim3 grid((cols+15)/16, (rows+15)/16);
    // permute_kernel<<<grid, block>>>(d_src, d_dst, rows, cols);
}
