#include <hip/hip_runtime.h>

// TODO: 实现 outer product kernel: dst[i*n+j] = x[i] * y[j]
__global__ void outer_product_kernel(const float* x, const float* y, float* dst, int m, int n) {
    // int i = blockIdx.y * blockDim.y + threadIdx.y;
    // int j = blockIdx.x * blockDim.x + threadIdx.x;
    // if (i < m && j < n) dst[i*n+j] = x[i] * y[j];
}

void outer_product_gpu(const float* d_x, const float* d_y, float* d_dst, int m, int n) {
    // dim3 block(16, 16);
    // dim3 grid((n+15)/16, (m+15)/16);
    // outer_product_kernel<<<grid, block>>>(d_x, d_y, d_dst, m, n);
}
