#include <hip/hip_runtime.h>

// TODO: 实现 flatten kernel (本质上是 copy)
__global__ void flatten_kernel(const float* src, float* dst, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) dst[idx] = src[idx];
}

void flatten_gpu(const float* d_src, float* d_dst, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // flatten_kernel<<<gs, bs>>>(d_src, d_dst, n);
}
