#include <hip/hip_runtime.h>

// TODO: 实现 hardswish kernel
__global__ void hardswish_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] * fmaxf(0.0f, fminf(1.0f, (x[idx]+3.0f)/6.0f));
}

void hardswish_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // hardswish_kernel<<<gs, bs>>>(d_x, d_y, n);
}
