#include <hip/hip_runtime.h>

// TODO: 实现 scatter kernel
__global__ void scatter_kernel(const float* src, float* dst, const int* indices, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) dst[indices[idx]] = src[idx];
}

void scatter_gpu(const float* d_src, float* d_dst, const int* d_indices, int n, int dst_size) {
    // HIP_CHECK(hipMemset(d_dst, 0, dst_size * sizeof(float)));
    // int bs = 256, gs = (n + bs - 1) / bs;
    // scatter_kernel<<<gs, bs>>>(d_src, d_dst, d_indices, n);
}
