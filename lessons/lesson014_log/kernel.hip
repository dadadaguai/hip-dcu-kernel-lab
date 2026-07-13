#include <hip/hip_runtime.h>

// TODO: 实现 log kernel
__global__ void log_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = logf(x[idx]);
}

void log_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // log_kernel<<<gs, bs>>>(d_x, d_y, n);
}
