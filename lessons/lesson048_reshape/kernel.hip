#include <hip/hip_runtime.h>

// TODO: 实现 reshape kernel (本质上是 copy，数据不变)
__global__ void reshape_kernel(const float* src, float* dst, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) dst[idx] = src[idx];
}

void reshape_gpu(const float* d_src, float* d_dst, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // reshape_kernel<<<gs, bs>>>(d_src, d_dst, n);
}
