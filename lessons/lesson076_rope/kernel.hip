#include <hip/hip_runtime.h>

// 实现 rope kernel
__global__ void rope_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] /* TODO */;
}

void rope_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // rope_kernel<<<gs, bs>>>(d_x, d_y, n);
}
