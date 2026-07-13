#include <hip/hip_runtime.h>

// TODO: 实现 softplus kernel
__global__ void softplus_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = logf(1.0f + expf(x[idx]));
}

void softplus_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // softplus_kernel<<<gs, bs>>>(d_x, d_y, n);
}
