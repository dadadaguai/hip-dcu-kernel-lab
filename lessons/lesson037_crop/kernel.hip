#include <hip/hip_runtime.h>

// TODO: 实现 crop kernel
__global__ void crop_kernel(const float* src, float* dst, int src_rows, int src_cols, int crop_top, int crop_left, int out_rows, int out_cols) {
    // int r = blockIdx.y * blockDim.y + threadIdx.y;
    // int c = blockIdx.x * blockDim.x + threadIdx.x;
    // if (r < out_rows && c < out_cols) dst[r*out_cols+c] = src[(r+crop_top)*src_cols + (c+crop_left)];
}

void crop_gpu(const float* d_src, float* d_dst, int src_rows, int src_cols, int crop_top, int crop_left, int out_rows, int out_cols) {
    // dim3 block(16, 16);
    // dim3 grid((out_cols+15)/16, (out_rows+15)/16);
    // crop_kernel<<<grid, block>>>(d_src, d_dst, src_rows, src_cols, crop_top, crop_left, out_rows, out_cols);
}
