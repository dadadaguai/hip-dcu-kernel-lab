#include <hip/hip_runtime.h>

// TODO: 实现 clamp kernel
__global__ void clamp_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = fmaxf(-1.0f, fminf(1.0f, x[idx]));
}

void clamp_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // clamp_kernel<<<gs, bs>>>(d_x, d_y, n);
}
