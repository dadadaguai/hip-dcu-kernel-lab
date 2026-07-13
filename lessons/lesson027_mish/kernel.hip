#include <hip/hip_runtime.h>

// TODO: 实现 mish kernel
__global__ void mish_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] * tanhf(logf(1.0f + expf(x[idx])));
}

void mish_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // mish_kernel<<<gs, bs>>>(d_x, d_y, n);
}
