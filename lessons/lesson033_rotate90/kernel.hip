#include <hip/hip_runtime.h>

// TODO: 实现 rotate90 kernel (顺时针旋转90度)
// dst[c * rows + (rows-1-r)] = src[r * cols + c]
__global__ void rotate90_kernel(const float* src, float* dst, int rows, int cols) {
    // int r = blockIdx.y * blockDim.y + threadIdx.y;
    // int c = blockIdx.x * blockDim.x + threadIdx.x;
    // if (r < rows && c < cols) dst[c * rows + (rows-1-r)] = src[r * cols + c];
}

void rotate90_gpu(const float* d_src, float* d_dst, int rows, int cols) {
    // dim3 block(16, 16);
    // dim3 grid((cols+15)/16, (rows+15)/16);
    // rotate90_kernel<<<grid, block>>>(d_src, d_dst, rows, cols);
}
