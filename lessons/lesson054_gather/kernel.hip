#include <hip/hip_runtime.h>

// TODO: 实现 gather kernel
__global__ void gather_kernel(const float* src, float* dst, const int* indices, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) dst[idx] = src[indices[idx]];
}

void gather_gpu(const float* d_src, float* d_dst, const int* d_indices, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // gather_kernel<<<gs, bs>>>(d_src, d_dst, d_indices, n);
}
