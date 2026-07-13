#include <hip/hip_runtime.h>

// TODO: 实现 swish kernel
__global__ void swish_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] / (1.0f + expf(-x[idx]));
}

void swish_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // swish_kernel<<<gs, bs>>>(d_x, d_y, n);
}
