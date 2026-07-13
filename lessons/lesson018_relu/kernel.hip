#include <hip/hip_runtime.h>

// TODO: 实现 relu kernel
__global__ void relu_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = fmaxf(0.0f, x[idx]);
}

void relu_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // relu_kernel<<<gs, bs>>>(d_x, d_y, n);
}
