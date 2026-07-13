#include <hip/hip_runtime.h>

// TODO: 实现 broadcast kernel
__global__ void broadcast_kernel(const float* src, float* dst, int k, int repeat) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < k * repeat) dst[idx] = src[idx % k];
}

void broadcast_gpu(const float* d_src, float* d_dst, int k, int repeat) {
    int n = k * repeat;
    int bs = 256, gs = (n + bs - 1) / bs;
    // broadcast_kernel<<<gs, bs>>>(d_src, d_dst, k, repeat);
}
