#include <hip/hip_runtime.h>

// TODO: 实现 abs kernel
__global__ void abs_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = fabsf(x[idx]);
}

void abs_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // abs_kernel<<<gs, bs>>>(d_x, d_y, n);
}
