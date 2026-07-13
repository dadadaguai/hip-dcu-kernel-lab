#include <hip/hip_runtime.h>

// TODO: 实现 padding kernel
__global__ void padding_kernel(const float* src, float* dst, int rows, int cols, int pad_top, int pad_left, int out_rows, int out_cols) {
    // int r = blockIdx.y * blockDim.y + threadIdx.y;
    // int c = blockIdx.x * blockDim.x + threadIdx.x;
    // if (r < rows && c < cols) dst[(r+pad_top)*out_cols + (c+pad_left)] = src[r*cols + c];
}

void padding_gpu(const float* d_src, float* d_dst, int rows, int cols, int pad_top, int pad_left, int out_rows, int out_cols) {
    // dim3 block(16, 16);
    // dim3 grid((cols+15)/16, (rows+15)/16);
    // padding_kernel<<<grid, block>>>(d_src, d_dst, rows, cols, pad_top, pad_left, out_rows, out_cols);
}
