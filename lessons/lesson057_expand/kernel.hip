#include <hip/hip_runtime.h>

// TODO: 实现 expand kernel (每个元素重复 repeat 次)
__global__ void expand_kernel(const float* src, float* dst, int k, int repeat) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < k * repeat) dst[idx] = src[idx / repeat];
}

void expand_gpu(const float* d_src, float* d_dst, int k, int repeat) {
    int n = k * repeat;
    int bs = 256, gs = (n + bs - 1) / bs;
    // expand_kernel<<<gs, bs>>>(d_src, d_dst, k, repeat);
}
