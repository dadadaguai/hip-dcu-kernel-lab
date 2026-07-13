#include <hip/hip_runtime.h>

// 实现 rmsnorm kernel
__global__ void rmsnorm_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] /* TODO */;
}

void rmsnorm_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // rmsnorm_kernel<<<gs, bs>>>(d_x, d_y, n);
}
